"""Where do the words stored into a closure environment come from? (Phase 2 / S7, pure.)

A tiny forward value-origin analysis over the instructions of **one function**, enough to answer
two questions about ocamlopt output without a decompiler:

1. *Creation sites*: for every closure block the function allocates, which value is stored in each
   environment word (a parameter of the creator, a code pointer, another closure allocated a few
   instructions earlier, a word of the creator's own environment, a call result, a constant, a
   module field...). That is what names the fields of ``env->...`` in the code of the closure.
2. *Closure calls*: which value is the closure at each ``call *code`` / ``caml_applyN`` (a field of
   the environment, a closure allocated here, a static closure...). That is what gives a call
   through a closure its callee when it is statically known.

The analysis is straight-line on purpose: state is dropped at every jump target that is not the
return point of an out-of-line GC call (``caml_call_gc`` preserves every register), and at every
call (OCaml calls destroy all registers; ``rax`` then holds the result). Unknown is always a
valid answer; a *wrong* origin is not, so nothing is guessed across control-flow merges.

Registers at entry follow the OCaml calling convention (``abi.INT_ARG_REGS``): the first
``nparams`` registers are parameters, the next one is the environment pointer of a closure
function. Ref: asmcomp/amd64/proc.ml, emit.mlp (Ialloc: ``sub r15, n`` then ``lea r, [r15+8]``),
cmm_helpers.ml (closure block layout).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum

from src.core import abi
from src.core.closure_calls import HelperKind, find_closure_call_sites, parse_helper
from src.core.header import decode_header
from src.core.heapclos import HeapClosure, decode_stored_closures
from src.core.insn import Insn, Operand, OpKind
from src.core.patterns import norm_name

_NO_DEF = frozenset({"cmp", "test", "push", "nop", "jmp", "call", "ret", "ucomisd", "comisd"})
# runtime/amd64.S: these save and restore every register (GC entry, stack growth, allocation)
_PRESERVING_CALLS = (
    "caml_call_gc", "caml_call_realloc_stack", "caml_alloc1", "caml_alloc2", "caml_alloc3",
    "caml_allocN",
)  # fmt: skip


class OK(Enum):
    """Kind of an :class:`Origin`."""

    UNKNOWN = "unknown"
    PARAM = "param"  # a = index of the OCaml argument
    ENV = "env"  # the environment pointer itself
    ENVFIELD = "envfield"  # a = word offset from the environment pointer
    IMM = "imm"  # a = 64-bit constant
    SYM = "sym"  # a = address of a symbol (``lea r, sym``): code, static closure, data
    MEMSYM = "memsym"  # a = address of a global whose *content* was loaded (a module field)
    ALLOC = "alloc"  # a = allocation group (ea of ``sub r15``), b = byte offset from the new r15
    CALL = "call"  # a = callee address (0 = indirect)


@dataclass(frozen=True, slots=True)
class Origin:
    kind: OK
    a: int = 0
    b: int = 0


UNKNOWN = Origin(OK.UNKNOWN)


@dataclass(frozen=True, slots=True)
class CallSite:
    """A call through a closure: ``closure`` is where the closure value came from."""

    ea: int
    closure: Origin
    nargs: int  # 0 when unknown


@dataclass(frozen=True, slots=True)
class SiteFn:
    entry: int
    arity: int
    offset_words: int  # position of the function inside the block


@dataclass(frozen=True, slots=True)
class CreationSite:
    """A closure block allocated by the analysed function."""

    header_ea: int
    group: int
    block_off: int  # byte offset of the header from the new r15
    funcs: tuple[SiteFn, ...]
    wosize: int
    env_start: int  # word index (from the first field) of the first environment word
    env: tuple[Origin, ...]  # one origin per environment word

    def pointer_offset(self, k: int) -> int:
        """Byte offset from the new r15 of the pointer to function ``k`` of the block."""
        return self.block_off + abi.HEADER_SIZE + abi.WORD_SIZE * self.funcs[k].offset_words


@dataclass(slots=True)
class Flow:
    """Result of :func:`analyse`."""

    sites: list[CreationSite] = field(default_factory=list)
    calls: list[CallSite] = field(default_factory=list)
    blocks: dict[int, tuple[Origin, ...]] = field(default_factory=dict)  # header_ea -> fields
    returns: list[Origin] = field(default_factory=list)  # rax at every ``ret``


# --------------------------------------------------------------------------- engine


def _is_gc_return_target(insns: Sequence[Insn], names: dict[int, str]) -> set[int]:
    """Targets reached only from out-of-line ``call caml_call_gc; jmp L`` stubs (registers kept).

    ``push``/``pop`` between the call and the jump are skipped (the stack-growth stub pops the
    frame size it pushed for ``caml_call_realloc_stack``).
    """

    def after_preserving_call(i: int) -> bool:
        j = i - 1
        while j >= 0 and insns[j].mnem in ("push", "pop"):
            j -= 1
        if j < 0 or not insns[j].is_call:
            return False
        name = norm_name(names.get(insns[j].branch_target or -1, ""))
        return name.startswith(_PRESERVING_CALLS)

    jumps_to: dict[int, list[int]] = {}  # target -> indexes of the jumping instructions
    for i, ins in enumerate(insns):
        if ins.is_jmp or ins.is_jcc:
            t = ins.branch_target
            if t is not None:
                jumps_to.setdefault(t, []).append(i)
    return {
        t for t, srcs in jumps_to.items() if all(insns[i].is_jmp and after_preserving_call(i) for i in srcs)
    }


def _jump_targets(insns: Sequence[Insn]) -> set[int]:
    return {t for ins in insns if (ins.is_jmp or ins.is_jcc) and (t := ins.branch_target) is not None}


class _State:
    def __init__(self) -> None:
        self.reg: dict[str, Origin] = {}
        self.stack: dict[int, Origin] = {}

    def clear(self) -> None:
        self.reg.clear()
        self.stack.clear()

    def get(self, r: str) -> Origin:
        return self.reg.get(r, UNKNOWN)

    def set(self, r: str, o: Origin) -> None:
        if o is UNKNOWN or o.kind is OK.UNKNOWN:
            self.reg.pop(r, None)
        else:
            self.reg[r] = o


def _signed(v: int) -> int:
    v &= abi.WORD_MASK
    return v - (1 << 64) if v >> 63 else v


def analyse(
    insns: Sequence[Insn],
    names: dict[int, str],
    *,
    nparams: int | None,
    has_env: bool = False,
    resolve_got: Callable[[int], int | None] | None = None,
) -> Flow:
    """Run the origin analysis over ``insns`` (ea-sorted, one function).

    ``nparams`` is the number of OCaml arguments in registers (``None``: unknown, so no
    register is assumed to hold a parameter); ``has_env`` marks the next register as the
    environment pointer. ``resolve_got(target)`` returns the address stored in a GOT slot (so
    ``mov r, [got]`` becomes a symbol address) or ``None`` when ``target`` is not a GOT slot.
    """
    st = _State()
    if nparams is not None:
        for i in range(min(nparams, len(abi.INT_ARG_REGS))):
            st.set(abi.INT_ARG_REGS[i], Origin(OK.PARAM, i))
        if has_env and nparams < len(abi.INT_ARG_REGS):
            st.set(abi.INT_ARG_REGS[nparams], Origin(OK.ENV))
    targets = _jump_targets(insns)
    benign = _is_gc_return_target(insns, names)
    call_sites = {s.ea: s for s in find_closure_call_sites(insns)}
    group = 0
    stores: dict[int, dict[int, Origin]] = {}  # group -> offset -> origin
    where: dict[int, dict[int, int]] = {}  # group -> offset -> ea of the store
    flow = Flow()
    stack_ok = True

    def value_of(op: Operand | None) -> Origin:
        if op is None:
            return UNKNOWN
        if op.kind is OpKind.REG:
            return st.get(op.reg)
        if op.kind is OpKind.IMM:
            return Origin(OK.IMM, op.imm & abi.WORD_MASK)
        return UNKNOWN

    jumpers: dict[int, list[int]] = {}  # target -> addresses of the jumps to it
    for ins in insns:
        if (ins.is_jmp or ins.is_jcc) and (t := ins.branch_target) is not None:
            jumpers.setdefault(t, []).append(ins.ea)
    snaps: dict[int, list[tuple[dict[str, Origin], dict[int, Origin]]]] = {}
    falls = True  # can control reach the next instruction from the previous one?

    for ins in insns:
        if ins.ea in targets and ins.ea not in benign:
            _merge(st, snaps.get(ins.ea, []), falls, all(j < ins.ea for j in jumpers.get(ins.ea, [])))
            stack_ok = True
        m, o0, o1 = ins.mnem, ins.op(0), ins.op(1)
        if (ins.is_jmp or ins.is_jcc) and (t := ins.branch_target) is not None and t > ins.ea:
            snaps.setdefault(t, []).append((dict(st.reg), dict(st.stack)))
        falls = not (ins.is_jmp or ins.is_ret)

        # --- closure calls: record where the closure came from ---------------------------------
        if ins.is_call or ins.is_jmp:
            cs = call_sites.get(ins.ea)
            if cs is not None:
                flow.calls.append(CallSite(ins.ea, st.get(abi.INT_ARG_REGS[1]), 1))
            else:
                h = parse_helper(norm_name(names.get(ins.branch_target or -1, "")))
                if h is not None and h.kind is HelperKind.APPLY and h.nargs < len(abi.INT_ARG_REGS):
                    flow.calls.append(CallSite(ins.ea, st.get(abi.INT_ARG_REGS[h.nargs]), h.nargs))

        if ins.is_ret:
            flow.returns.append(st.get(abi.RETURN_REG))
            continue

        # --- calls ---------------------------------------------------------------------------
        if ins.is_call:
            callee = norm_name(names.get(ins.branch_target or -1, ""))
            if not callee.startswith(_PRESERVING_CALLS):
                st.reg.clear()
                tgt = ins.branch_target or 0
                st.set(abi.RETURN_REG, Origin(OK.CALL, tgt))
            continue
        if o0 is None:
            continue

        # --- stores ------------------------------------------------------------------------
        if o0.kind is OpKind.MEM:
            if m != "mov" or o0.size not in (0, abi.WORD_SIZE) or o0.index:
                continue
            v = value_of(o1)
            base = st.get(o0.base) if o0.base else UNKNOWN
            if base.kind is OK.ALLOC:
                off = base.b + o0.disp
                stores.setdefault(base.a, {})[off] = v
                where.setdefault(base.a, {})[off] = ins.ea
            elif o0.base == "rsp" and stack_ok:
                if v.kind is OK.UNKNOWN:
                    st.stack.pop(o0.disp, None)
                else:
                    st.stack[o0.disp] = v
            continue
        if o0.kind is not OpKind.REG:
            continue
        r = o0.reg

        # --- stack pointer bookkeeping -------------------------------------------------------
        if r == "rsp":
            # ``mov rsp, x`` switches stacks around C calls (the slots survive); arithmetic moves it
            if m in ("add", "sub", "lea", "and", "xor"):
                st.stack.clear()
            continue

        # --- register definitions ------------------------------------------------------------
        if m == "mov" and o1 is not None:
            if o1.kind is OpKind.REG:
                st.set(r, st.get(o1.reg))
            elif o1.kind is OpKind.IMM:
                st.set(r, Origin(OK.IMM, o1.imm & abi.WORD_MASK))
            elif o1.kind is OpKind.MEM and o1.size in (0, abi.WORD_SIZE):
                st.set(r, _load(st, o1, resolve_got, stack_ok))
            else:
                st.set(r, UNKNOWN)
            continue
        if m == "lea" and o1 is not None and o1.kind is OpKind.MEM:
            st.set(r, _lea(st, o1, group))
            continue
        if m == "sub" and r == abi.ALLOC_PTR_REG and (o1 is not None and o1.kind is OpKind.IMM):
            group = ins.ea
            continue
        if m in ("add", "sub") and o1 is not None and o1.kind is OpKind.IMM:
            cur = st.get(r)  # pointer arithmetic on an allocation / symbol address
            delta = o1.imm if m == "add" else -o1.imm
            if cur.kind is OK.ALLOC:
                st.set(r, Origin(OK.ALLOC, cur.a, cur.b + delta))
                continue
            if cur.kind is OK.SYM:
                st.set(r, Origin(OK.SYM, cur.a + delta))
                continue
        if m in _NO_DEF:
            continue
        st.reg.pop(r, None)

    _collect(flow, stores, where)
    return flow


def _merge(
    st: _State,
    snaps: list[tuple[dict[str, Origin], dict[int, Origin]]],
    falls: bool,
    forward_only: bool,
) -> None:
    """State at a jump target: what every incoming path agrees on (nothing if a path is unknown)."""
    if not forward_only:
        st.clear()
        return
    paths = list(snaps)
    if falls:
        paths.append((dict(st.reg), dict(st.stack)))
    if not paths:
        st.clear()
        return
    reg, stack = paths[0]
    st.reg = {k: v for k, v in reg.items() if all(p[0].get(k) == v for p in paths[1:])}
    st.stack = {k: v for k, v in stack.items() if all(p[1].get(k) == v for p in paths[1:])}


def _load(st: _State, mem: Operand, resolve_got: Callable[[int], int | None] | None,
          stack_ok: bool) -> Origin:  # fmt: skip
    if mem.index:
        return UNKNOWN
    if mem.base in ("", "rip") and mem.target is not None:
        if resolve_got is not None:
            real = resolve_got(mem.target)
            if real is not None:
                return Origin(OK.SYM, real)
        return Origin(OK.MEMSYM, mem.target)
    if mem.base == "rsp":
        return st.stack.get(mem.disp, UNKNOWN) if stack_ok else UNKNOWN
    base = st.get(mem.base)
    if base.kind is OK.ENV and mem.disp >= 0 and mem.disp % abi.WORD_SIZE == 0:
        return Origin(OK.ENVFIELD, mem.disp // abi.WORD_SIZE)
    if base.kind is OK.SYM:  # a word of a static block / module: its content
        return Origin(OK.MEMSYM, base.a + mem.disp)
    return UNKNOWN


def _lea(st: _State, mem: Operand, group: int) -> Origin:
    if mem.index:
        return UNKNOWN
    if mem.base == abi.ALLOC_PTR_REG and group:
        return Origin(OK.ALLOC, group, mem.disp)
    if mem.base in ("", "rip") and mem.target is not None and mem.disp == 0:
        return Origin(OK.SYM, mem.target)
    base = st.get(mem.base) if mem.base else UNKNOWN
    if base.kind is OK.ALLOC:
        return Origin(OK.ALLOC, base.a, base.b + mem.disp)
    return UNKNOWN


def _collect(flow: Flow, stores: dict[int, dict[int, Origin]], where: dict[int, dict[int, int]]) -> None:
    """Decode the blocks written through every allocation group."""
    for g in sorted(stores):
        words: dict[int, int] = {}
        for off, o in stores[g].items():
            if o.kind in (OK.IMM, OK.SYM):
                words[off] = o.a
        for off, o in sorted(stores[g].items()):
            if o.kind is not OK.IMM:
                continue
            h = decode_header(o.a)
            if h.wosize <= 0 or h.wosize > 4096:
                continue
            flow.blocks[where[g][off]] = tuple(
                stores[g].get(off + abi.HEADER_SIZE + abi.WORD_SIZE * j, UNKNOWN)
                for j in range(h.wosize)
            )
        inv = {addr: ea for addr, ea in where[g].items()}
        for hc in decode_stored_closures(words, inv):
            site = _site_of(hc, g, inv, stores[g])
            if site is not None:
                flow.sites.append(site)


def _site_of(hc: HeapClosure, group: int, inv: dict[int, int], stores: dict[int, Origin]) -> CreationSite | None:
    off = next((o for o, ea in inv.items() if ea == hc.header_ea), None)
    if off is None:
        return None
    funcs = tuple(SiteFn(f.entry, f.arity, f.offset_words) for f in hc.funcs)
    last = funcs[-1]
    env_start = last.offset_words + (2 if last.arity == 1 else 3)
    wosize = hc.funcs[0].wosize
    base = off + abi.HEADER_SIZE
    env = tuple(
        stores.get(base + abi.WORD_SIZE * (env_start + j), UNKNOWN) for j in range(wosize - env_start)
    )
    return CreationSite(hc.header_ea, group, off, funcs, wosize, env_start, env)


def site_function(sites: Sequence[CreationSite], o: Origin) -> tuple[CreationSite, int] | None:
    """``(site, k)`` when ``o`` points at function ``k`` of a closure block of ``sites``."""
    if o.kind is not OK.ALLOC:
        return None
    for s in sites:
        if s.group != o.a:
            continue
        for k in range(len(s.funcs)):
            if s.pointer_offset(k) == o.b:
                return s, k
    return None


__all__ = [
    "OK", "UNKNOWN", "CallSite", "CreationSite", "Flow", "Origin", "SiteFn", "analyse",
    "site_function",
]  # fmt: skip
