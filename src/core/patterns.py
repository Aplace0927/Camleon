"""Runtime code-pattern catalog for ocamlopt 5.x x86-64 (WP4.1).

Pure matchers over a ``list[Insn]`` (address-ordered, Intel operand order, see
``src/core/insn.py``) and an ABI ``Profile``. Each matcher returns frozen ``Match`` records
``(kind, start_ea, end_ea, params)``; ``end_ea`` is exclusive (end of the last instruction).

Ground truth: ``asmcomp/amd64/emit.mlp`` (Ialloc, Ipoll, Lpushtrap/Lpoptrap/Lraise,
Iextcall, bound_error_label, fundecl stack check) and ABI doc sections 8 and 11. Domain-state
offsets always come from ``profile.domain_state`` (they differ in 5.0).

Callee names come from the caller-supplied ``names`` mapping ``ea -> symbol`` (the IDA adapter
builds it); PLT/thunk decorations are stripped by :func:`norm_name`. Matching never needs
names for the non-call parts, so a stripped runtime only loses the call-based kinds.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from src.core import abi
from src.core.header import decode_header
from src.core.insn import Insn, Operand, OpKind


class Kind(StrEnum):
    ALLOC_INLINE = "alloc_inline"
    ALLOC_CALL = "alloc_call"
    POLL = "poll"
    GC_SLOWPATH = "gc_slowpath"
    STACK_CHECK = "stack_check"
    STACK_REALLOC = "stack_realloc"  # overflow tail of STACK_CHECK
    TRY_PUSH = "try_push"
    TRY_POP = "try_pop"
    RAISE = "raise"
    RAISE_NOTRACE = "raise_notrace"
    BOUND_ERROR = "bound_error"
    BOUND_CHECK = "bound_check"
    C_CALL_NOALLOC = "c_call_noalloc"
    C_CALL_ALLOC = "c_call_alloc"
    C_CALL_STACK_ARGS = "c_call_stack_args"


@dataclass(frozen=True, slots=True)
class Match:
    kind: Kind
    start_ea: int
    end_ea: int  # exclusive
    params: dict[str, Any] = field(default_factory=dict, compare=True)


@dataclass(frozen=True, slots=True)
class AllocBlock:
    """One block carved out of an allocation. ``offset``: header address minus the new r15."""

    offset: int
    wosize: int
    tag: int
    color: int
    header_ea: int  # address of the ``mov qword [reg-8], hdr`` instruction

    @property
    def field_offset(self) -> int:
        """Offset of field 0 (the value pointer) from the new r15."""
        return self.offset + abi.HEADER_SIZE


Names = Mapping[int, str]

# runtime/amd64.S entry points referenced by emit.mlp.
_CALL_GC = "caml_call_gc"
_REALLOC_STACK = "caml_call_realloc_stack"
_BOUND_ERROR = "caml_ml_array_bound_error"
_C_CALL = "caml_c_call"
_C_CALL_STACK_ARGS = "caml_c_call_stack_args"
_RAISE = {"caml_raise_exn": "regular", "caml_reraise_exn": "reraise"}
# emit.mlp Ialloc: n = 16/24/32 -> caml_alloc1/2/3, otherwise ``sub r15, n; call caml_allocN``.
_ALLOC_FIXED = {"caml_alloc1": 16, "caml_alloc2": 24, "caml_alloc3": 32}
_ALLOC_N = "caml_allocN"

# Instructions whose first operand is read-only (do not define a register).
_NO_DEF = frozenset({"cmp", "test", "push", "nop", "jmp", "call", "ret", "ucomisd", "comisd"})

# Register holding the OCaml rsp across a noalloc C call: rbx on 5.1+, rbp on 5.0 (observed).
_SAVE_REGS = frozenset({"rbx", "rbp"})

_MAX_BODY_INSNS = 96  # lookahead cap when following an allocation body


def norm_name(name: str) -> str:
    """Strip PLT/thunk decoration: ``caml_call_gc@PLT``, ``.caml_call_gc``, ``j_caml_call_gc``."""
    n = name
    for suf in ("@PLT", "@plt"):
        n = n.removesuffix(suf)
    n = n.removeprefix(".")
    if n.startswith("j_"):
        n = n[2:]
    return n


def _callee(ins: Insn, names: Names) -> str:
    """Normalised name of a direct call/jmp target ('' if unknown or indirect)."""
    t = ins.branch_target
    if t is None:
        return ""
    return norm_name(names.get(t, ""))


def _is_reg(op: Operand | None, name: str) -> bool:
    return op is not None and op.kind is OpKind.REG and op.reg == name


def _is_imm(op: Operand | None) -> bool:
    return op is not None and op.kind is OpKind.IMM


def _is_dom(op: Operand | None, off: int) -> bool:
    """``op`` is ``[r14 + off]`` (domain-state field)."""
    return (
        op is not None
        and op.kind is OpKind.MEM
        and op.base == abi.DOMAIN_STATE_REG
        and not op.index
        and op.disp == off
    )


def _is_alloc_ptr_sub(ins: Insn) -> bool:
    return (
        ins.mnem == "sub"
        and _is_reg(ins.op(0), abi.ALLOC_PTR_REG)
        and _is_imm(ins.op(1))
    )


def _is_young_cmp(ins: Insn, profile: abi.Profile) -> bool:
    """``cmp r15, [r14 + young_limit]``"""
    return (
        ins.mnem == "cmp"
        and _is_reg(ins.op(0), abi.ALLOC_PTR_REG)
        and _is_dom(ins.op(1), profile.domain_state.young_limit)
    )


def _is_lea_young(ins: Insn) -> bool:
    """``lea dst, [r15 + 8]``"""
    o1 = ins.op(1)
    return (
        ins.mnem == "lea"
        and ins.op(0) is not None
        and ins.op(0).kind is OpKind.REG  # type: ignore[union-attr]
        and o1 is not None
        and o1.kind is OpKind.MEM
        and o1.base == abi.ALLOC_PTR_REG
        and not o1.index
        and o1.disp == abi.HEADER_SIZE
    )


# --- allocation body analysis ---------------------------------------------------------------


def _scan_alloc_body(
    insns: Sequence[Insn], start: int, dst: str, nbytes: int | None
) -> tuple[list[AllocBlock], int]:
    """Follow the code after ``lea dst,[r15+8]`` and collect header stores.

    Registers holding ``r15 + k`` (the new r15) are tracked through ``lea``/``add``/``sub``/``mov``;
    ``mov qword [reg-8], imm`` with a tracked ``reg`` is a block header (combined allocations
    carve blocks top-down, ABI doc section 11). Stops at any branch, when ``nbytes`` are covered,
    when nothing is tracked any more, or after ``_MAX_BODY_INSNS``.
    """
    reg_off: dict[str, int] = {dst: abi.HEADER_SIZE} if dst else {}
    blocks: list[AllocBlock] = []
    covered = 0
    for k in range(start, min(len(insns), start + _MAX_BODY_INSNS)):
        ins = insns[k]
        if ins.is_branch or not reg_off:
            break
        m, o0, o1 = ins.mnem, ins.op(0), ins.op(1)
        if (
            m == "mov"
            and o0 is not None
            and o0.kind is OpKind.MEM
            and o0.base in reg_off
            and not o0.index
            and o0.disp == -abi.HEADER_SIZE
            and o0.size in (0, abi.WORD_SIZE)
            and _is_imm(o1)
        ):
            h = decode_header(o1.imm & abi.WORD_MASK)  # type: ignore[union-attr]
            blocks.append(
                AllocBlock(reg_off[o0.base] - abi.HEADER_SIZE, h.wosize, h.tag, h.color, ins.ea)
            )
            covered += (h.wosize + 1) * abi.WORD_SIZE
            if nbytes is not None and covered >= nbytes:
                break
            continue
        if o0 is None or o0.kind is not OpKind.REG:
            continue
        if m == "lea" and o1 is not None and o1.kind is OpKind.MEM and o1.base in reg_off:
            if not o1.index:
                reg_off[o0.reg] = reg_off[o1.base] + o1.disp
                continue
        elif m in ("add", "sub") and o0.reg in reg_off and _is_imm(o1):
            reg_off[o0.reg] += o1.imm if m == "add" else -o1.imm  # type: ignore[union-attr]
            continue
        elif m == "mov" and o1 is not None and o1.kind is OpKind.REG and o1.reg in reg_off:
            reg_off[o0.reg] = reg_off[o1.reg]
            continue
        if m not in _NO_DEF:
            reg_off.pop(o0.reg, None)
    return blocks, covered


def _alloc_params(
    insns: Sequence[Insn], after: int, nbytes: int | None
) -> tuple[dict[str, Any], int]:
    """Common params after the allocation instruction(s). ``after`` = index of next insn.

    Returns (params, index of the last instruction included in the match).
    """
    dst = ""
    last = after - 1
    if after < len(insns) and _is_lea_young(insns[after]):
        dst = insns[after].op(0).reg  # type: ignore[union-attr]
        last = after
    blocks, covered = _scan_alloc_body(insns, last + 1, dst, nbytes)
    params: dict[str, Any] = {
        "dst": dst,
        "blocks": tuple(blocks),
        "covered_bytes": covered,
        "complete": nbytes is not None and covered == nbytes and bool(blocks),
    }
    return params, last


# --- matchers -------------------------------------------------------------------------------


def find_alloc_inline(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``sub r15, N; cmp r15, [r14+young_limit]; jb gc`` (+ ``lea dst,[r15+8]``, header stores)."""
    out: list[Match] = []
    for i in range(len(insns) - 2):
        sub, cmp_, jb = insns[i], insns[i + 1], insns[i + 2]
        if not (_is_alloc_ptr_sub(sub) and _is_young_cmp(cmp_, profile) and jb.mnem == "jb"):
            continue
        n = sub.op(1).imm  # type: ignore[union-attr]
        params, last = _alloc_params(insns, i + 3, n)
        params.update(bytes=n, words=n // abi.WORD_SIZE, gc_label=jb.branch_target)
        out.append(Match(Kind.ALLOC_INLINE, sub.ea, insns[last].end, params))
    return out


def find_alloc_call(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``call caml_alloc1/2/3`` or ``sub r15, N; call caml_allocN`` (+ ``lea``, header stores)."""
    names = names or {}
    out: list[Match] = []
    for i, ins in enumerate(insns):
        if not ins.is_call:
            continue
        callee = _callee(ins, names)
        start_ea = ins.ea
        if callee in _ALLOC_FIXED:
            n: int | None = _ALLOC_FIXED[callee]
        elif callee == _ALLOC_N:
            n = None
            if i > 0 and _is_alloc_ptr_sub(insns[i - 1]):
                n = insns[i - 1].op(1).imm  # type: ignore[union-attr]
                start_ea = insns[i - 1].ea
        else:
            continue
        params, last = _alloc_params(insns, i + 1, n)
        params.update(
            bytes=n, words=None if n is None else n // abi.WORD_SIZE, callee=callee
        )
        out.append(Match(Kind.ALLOC_CALL, start_ea, insns[max(last, i)].end, params))
    return out


def find_poll(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``cmp r15,[r14+young_limit]; jbe gc`` (or ``ja ret; jmp gc``) not preceded by ``sub r15``."""
    out: list[Match] = []
    for i in range(len(insns) - 1):
        cmp_, jcc = insns[i], insns[i + 1]
        if not _is_young_cmp(cmp_, profile):
            continue
        if i > 0 and _is_alloc_ptr_sub(insns[i - 1]):
            continue  # allocation check
        if jcc.mnem == "jbe":
            out.append(
                Match(
                    Kind.POLL, cmp_.ea, jcc.end,
                    {"jcc": "jbe", "gc_label": jcc.branch_target, "return_label": None},
                )  # fmt: skip
            )
        elif jcc.mnem == "ja" and i + 2 < len(insns) and insns[i + 2].is_jmp:
            out.append(
                Match(
                    Kind.POLL, cmp_.ea, insns[i + 2].end,
                    {
                        "jcc": "ja", "gc_label": insns[i + 2].branch_target,
                        "return_label": jcc.branch_target,
                    },
                )  # fmt: skip
            )
    return out


def find_gc_slowpath(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``call caml_call_gc; jmp back``. ``start_ea`` is the label targeted by the jb/jbe."""
    names = names or {}
    out: list[Match] = []
    for i in range(len(insns) - 1):
        call, jmp = insns[i], insns[i + 1]
        if call.is_call and _callee(call, names) == _CALL_GC and jmp.is_jmp:
            out.append(
                Match(
                    Kind.GC_SLOWPATH, call.ea, jmp.end,
                    {"back": jmp.branch_target, "frame_ret": call.end},
                )  # fmt: skip
            )
    return out


def _frame_from_stack_offset(profile: abi.Profile, k: int) -> int | None:
    """frame = K - 8*(Stack_ctx_words + Stack_threshold_words) (emit.mlp fundecl; ABI doc 8)."""
    frame = k - abi.WORD_SIZE * (profile.stack_ctx_words + profile.stack_threshold_words)
    return frame if frame >= 0 and frame % abi.WORD_SIZE == 0 else None


def find_stack_check(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``lea r10,[rsp-K]; cmp r10,[r14+current_stack]; jb ovf``."""
    out: list[Match] = []
    for i in range(len(insns) - 2):
        lea, cmp_, jb = insns[i], insns[i + 1], insns[i + 2]
        o1 = lea.op(1)
        if not (
            lea.mnem == "lea"
            and _is_reg(lea.op(0), "r10")
            and o1 is not None
            and o1.kind is OpKind.MEM
            and o1.base == "rsp"
            and not o1.index
            and o1.disp < 0
            and cmp_.mnem == "cmp"
            and _is_reg(cmp_.op(0), "r10")
            and _is_dom(cmp_.op(1), profile.domain_state.current_stack)
            and jb.mnem == "jb"
        ):
            continue
        k = -o1.disp
        out.append(
            Match(
                Kind.STACK_CHECK, lea.ea, jb.end,
                {
                    "offset": k,
                    "frame_size": _frame_from_stack_offset(profile, k),
                    "overflow_label": jb.branch_target,
                },
            )  # fmt: skip
        )
    return out


def find_stack_realloc(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """Overflow tail ``push imm; call caml_call_realloc_stack; pop r10; jmp back``."""
    names = names or {}
    out: list[Match] = []
    for i in range(len(insns) - 3):
        push, call, pop, jmp = insns[i : i + 4]
        if not (
            push.mnem == "push"
            and _is_imm(push.op(0))
            and call.is_call
            and _callee(call, names) == _REALLOC_STACK
            and pop.mnem == "pop"
            and _is_reg(pop.op(0), "r10")
            and jmp.is_jmp
        ):
            continue
        v = push.op(0).imm  # type: ignore[union-attr]
        frame = (v - profile.stack_threshold_words) * abi.WORD_SIZE
        out.append(
            Match(
                Kind.STACK_REALLOC, push.ea, jmp.end,
                {
                    "push_imm": v,
                    "frame_size": frame if frame >= 0 else None,
                    "back": jmp.branch_target,
                },
            )  # fmt: skip
        )
    return out


def find_try_push(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``lea r11,[rip+h]; push r11; push [r14+exn_handler]; mov [r14+exn_handler], rsp``."""
    exn = profile.domain_state.exn_handler
    out: list[Match] = []
    for i in range(len(insns) - 3):
        a, b, c, d = insns[i : i + 4]
        src = a.op(1)
        if not (
            a.mnem in ("lea", "mov")
            and _is_reg(a.op(0), "r11")
            and src is not None
            and src.kind in (OpKind.MEM, OpKind.IMM)
            and b.mnem == "push"
            and _is_reg(b.op(0), "r11")
            and c.mnem == "push"
            and _is_dom(c.op(0), exn)
            and d.mnem == "mov"
            and _is_dom(d.op(0), exn)
            and _is_reg(d.op(1), "rsp")
        ):
            continue
        handler = src.target if src.kind is OpKind.MEM else src.imm
        out.append(Match(Kind.TRY_PUSH, a.ea, d.end, {"handler": handler}))
    return out


def find_try_pop(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``pop [r14+exn_handler]; add rsp, 8``."""
    exn = profile.domain_state.exn_handler
    out: list[Match] = []
    for i in range(len(insns) - 1):
        a, b = insns[i], insns[i + 1]
        o1 = b.op(1)
        if (
            a.mnem == "pop"
            and _is_dom(a.op(0), exn)
            and b.mnem == "add"
            and _is_reg(b.op(0), "rsp")
            and _is_imm(o1)
            and o1.imm == abi.WORD_SIZE  # type: ignore[union-attr]
        ):
            out.append(Match(Kind.TRY_POP, a.ea, b.end, {}))
    return out


def find_raise(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``call caml_raise_exn`` / ``call caml_reraise_exn``."""
    names = names or {}
    out: list[Match] = []
    for ins in insns:
        if ins.is_call:
            c = _callee(ins, names)
            if c in _RAISE:
                out.append(
                    Match(Kind.RAISE, ins.ea, ins.end, {"mode": _RAISE[c], "callee": c})
                )
    return out


def find_raise_notrace(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``mov rsp,[r14+exn]; pop [r14+exn]; pop r11; jmp r11``."""
    exn = profile.domain_state.exn_handler
    out: list[Match] = []
    for i in range(len(insns) - 3):
        a, b, c, d = insns[i : i + 4]
        if (
            a.mnem == "mov"
            and _is_reg(a.op(0), "rsp")
            and _is_dom(a.op(1), exn)
            and b.mnem == "pop"
            and _is_dom(b.op(0), exn)
            and c.mnem == "pop"
            and _is_reg(c.op(0), "r11")
            and d.mnem == "jmp"
            and _is_reg(d.op(0), "r11")
        ):
            out.append(Match(Kind.RAISE_NOTRACE, a.ea, d.end, {}))
    return out


def find_bound_error(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``call caml_ml_array_bound_error`` (the shared or per-site error tail)."""
    names = names or {}
    return [
        Match(Kind.BOUND_ERROR, i.ea, i.end, {})
        for i in insns
        if i.is_call and _callee(i, names) == _BOUND_ERROR
    ]


def find_bound_check(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``[mov r,[x-8]; shr r,s;] cmp ..; jbe err`` where ``err`` is a bound-error call."""
    names = names or {}
    err_eas = {
        i.ea for i in insns if i.is_call and _callee(i, names) == _BOUND_ERROR
    }
    out: list[Match] = []
    for i in range(1, len(insns)):
        jbe = insns[i]
        if jbe.mnem != "jbe" or jbe.branch_target not in err_eas:
            continue
        cmp_ = insns[i - 1]
        if cmp_.mnem != "cmp":
            continue
        params: dict[str, Any] = {"error_label": jbe.branch_target, "header_loaded": False}
        start = cmp_.ea
        if i >= 3:
            ld, sh = insns[i - 3], insns[i - 2]
            ldm, ldr = ld.op(1), ld.op(0)
            if (
                ld.mnem == "mov"
                and ldr is not None
                and ldr.kind is OpKind.REG
                and ldm is not None
                and ldm.kind is OpKind.MEM
                and not ldm.index
                and ldm.disp == -abi.HEADER_SIZE
                and sh.mnem == "shr"
                and _is_reg(sh.op(0), ldr.reg)
                and _is_imm(sh.op(1))
            ):
                start = ld.ea
                params.update(
                    header_loaded=True, array_reg=ldm.base, len_reg=ldr.reg,
                    shift=sh.op(1).imm,  # type: ignore[union-attr]
                )  # fmt: skip
        if not params["header_loaded"] and i >= 2:
            # constant index: ``mov r,[x-8]; cmp r, imm; jbe`` compares the raw header word.
            ld = insns[i - 2]
            ldm, ldr = ld.op(1), ld.op(0)
            if (
                ld.mnem == "mov"
                and ldr is not None
                and ldr.kind is OpKind.REG
                and ldm is not None
                and ldm.kind is OpKind.MEM
                and not ldm.index
                and ldm.disp == -abi.HEADER_SIZE
                and _is_reg(cmp_.op(0), ldr.reg)
                and _is_imm(cmp_.op(1))
            ):
                start = ld.ea
                params.update(
                    header_loaded=True, array_reg=ldm.base, len_reg=ldr.reg, shift=0,
                    const_index=True,
                )  # fmt: skip
        out.append(Match(Kind.BOUND_CHECK, start, jbe.end, params))
    return out


def find_c_call_noalloc(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``mov S,rsp; mov rsp,[r14+c_stack]; call f; mov rsp,S`` (S = rbx; rbp on 5.0)."""
    names = names or {}
    cs = profile.domain_state.c_stack
    out: list[Match] = []
    for i in range(len(insns) - 3):
        a, b, c, d = insns[i : i + 4]
        if (
            a.mnem == "mov"
            and a.op(0) is not None
            and a.op(0).kind is OpKind.REG  # type: ignore[union-attr]
            and a.op(0).reg in _SAVE_REGS  # type: ignore[union-attr]
            and _is_reg(a.op(1), "rsp")
            and b.mnem == "mov"
            and _is_reg(b.op(0), "rsp")
            and _is_dom(b.op(1), cs)
            and c.is_call
            and d.mnem == "mov"
            and _is_reg(d.op(0), "rsp")
            and _is_reg(d.op(1), a.op(0).reg)  # type: ignore[union-attr]
        ):
            out.append(
                Match(
                    Kind.C_CALL_NOALLOC, a.ea, d.end,
                    {
                        "func_ea": c.branch_target, "func": _callee(c, names),
                        "saved_reg": a.op(0).reg,  # type: ignore[union-attr]
                    },
                )  # fmt: skip
            )
    return out


def _load_func(ins: Insn, names: Names) -> tuple[bool, int | None, str]:
    """``lea/mov rax, f`` -> (is_load, func_ea, func name)."""
    o1 = ins.op(1)
    if not (
        ins.mnem in ("lea", "mov") and _is_reg(ins.op(0), "rax") and o1 is not None
        and o1.kind in (OpKind.MEM, OpKind.IMM)
    ):  # fmt: skip
        return False, None, ""
    ea = o1.target if o1.kind is OpKind.MEM else o1.imm
    return True, ea, norm_name(names.get(ea, "")) if ea is not None else ""


def find_c_call_alloc(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``lea/mov rax, f; call caml_c_call``."""
    names = names or {}
    out: list[Match] = []
    for i in range(1, len(insns)):
        call = insns[i]
        if not (call.is_call and _callee(call, names) == _C_CALL):
            continue
        ok, fea, fname = _load_func(insns[i - 1], names)
        out.append(
            Match(
                Kind.C_CALL_ALLOC, insns[i - 1].ea if ok else call.ea, call.end,
                {"func_ea": fea, "func": fname, "func_loaded": ok},
            )  # fmt: skip
        )
    return out


def _is_r13_from_rsp(insn: Insn) -> bool:
    """``mov r13, rsp`` (5.1+) or ``lea r13, [rsp+K]`` (5.0)."""
    if not _is_reg(insn.op(0), "r13"):
        return False
    if insn.mnem == "mov":
        return _is_reg(insn.op(1), "rsp")
    o = insn.op(1)
    return (
        insn.mnem == "lea" and o is not None and o.kind is OpKind.MEM
        and o.base == "rsp" and not o.index
    )  # fmt: skip


def find_c_call_stack_args(
    insns: Sequence[Insn], profile: abi.Profile, names: Names | None = None
) -> list[Match]:
    """``mov r13,rsp; lea r12,[rsp+K]; lea/mov rax,f; call caml_c_call_stack_args``.

    OCaml 5.0 sets r13 with ``lea r13,[rsp+base]`` instead of ``mov r13,rsp``
    ([5.0.0] asmcomp/amd64/emit.mlp:545-547; docs/04-gc.md finding F4).
    """
    names = names or {}
    out: list[Match] = []
    for i in range(3, len(insns)):
        a, b, c, call = insns[i - 3 : i + 1]
        o1 = b.op(1)
        if not (
            call.is_call
            and _callee(call, names) == _C_CALL_STACK_ARGS
            and _is_r13_from_rsp(a)
            and b.mnem == "lea"
            and _is_reg(b.op(0), "r12")
            and o1 is not None
            and o1.kind is OpKind.MEM
            and o1.base == "rsp"
        ):
            continue
        ok, fea, fname = _load_func(c, names)
        if not ok:
            continue
        out.append(
            Match(
                Kind.C_CALL_STACK_ARGS, a.ea, call.end,
                {"stack_bytes": o1.disp, "func_ea": fea, "func": fname},
            )  # fmt: skip
        )
    return out


Matcher = Callable[[Sequence[Insn], abi.Profile, "Names | None"], list[Match]]

MATCHERS: dict[Kind, Matcher] = {
    Kind.ALLOC_INLINE: find_alloc_inline,
    Kind.ALLOC_CALL: find_alloc_call,
    Kind.POLL: find_poll,
    Kind.GC_SLOWPATH: find_gc_slowpath,
    Kind.STACK_CHECK: find_stack_check,
    Kind.STACK_REALLOC: find_stack_realloc,
    Kind.TRY_PUSH: find_try_push,
    Kind.TRY_POP: find_try_pop,
    Kind.RAISE: find_raise,
    Kind.RAISE_NOTRACE: find_raise_notrace,
    Kind.BOUND_ERROR: find_bound_error,
    Kind.BOUND_CHECK: find_bound_check,
    Kind.C_CALL_NOALLOC: find_c_call_noalloc,
    Kind.C_CALL_ALLOC: find_c_call_alloc,
    Kind.C_CALL_STACK_ARGS: find_c_call_stack_args,
}


def find_all(
    insns: Sequence[Insn], profile: abi.Profile | None = None, names: Names | None = None
) -> list[Match]:
    """Run every matcher; result sorted by ``(start_ea, kind)``. ``insns`` must be ea-sorted."""
    prof = profile or abi.DEFAULT_PROFILE
    out: list[Match] = []
    for fn in MATCHERS.values():
        out.extend(fn(insns, prof, names))
    out.sort(key=lambda m: (m.start_ea, m.kind.value))
    return out


def describe(m: Match) -> str:
    """One-line human description (used for IDA comments)."""
    p = m.params
    k = m.kind
    if k in (Kind.ALLOC_INLINE, Kind.ALLOC_CALL):
        s = f"{k.value}: {p['bytes']} bytes"
        blocks = p["blocks"]
        if blocks:
            s += " = " + " + ".join(f"[wosize {b.wosize} tag {b.tag}]" for b in blocks)
        return s
    if k is Kind.STACK_CHECK:
        return f"stack_check: frame {p['frame_size']} bytes"
    if k is Kind.STACK_REALLOC:
        return f"stack_realloc: frame {p['frame_size']} bytes"
    if k is Kind.RAISE:
        return f"raise ({p['mode']})"
    if k in (Kind.C_CALL_NOALLOC, Kind.C_CALL_ALLOC, Kind.C_CALL_STACK_ARGS):
        return f"{k.value}: {p['func'] or '?'}"
    if k is Kind.BOUND_CHECK:
        return "bound_check" + (f" (len in {p['len_reg']})" if p.get("header_loaded") else "")
    return k.value
