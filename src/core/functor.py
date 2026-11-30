"""What a functor body returns: the module block it allocates (Phase 2 / S4). Pure (contract C1).

A functor (``module Make (X : S) = struct ... end``) is an ordinary function (ABI doc section 5): it
receives the argument module block in the first OCaml argument register(s) and returns a freshly
allocated module block, the *result*. Its words are the functor body's bindings in definition
order: closures created in the body (``g``, ``h``: header ``Closure_tag`` with a code pointer, a
closinfo and the environment, usually allocated in one combined allocation with the result
block), static closures, constants, and values computed from the argument (``X.v + 1``).

:func:`analyze_functor` replays the straight-line code of the function (as the module entry
simulation does, the allocation region is tracked per ``r15`` epoch) and reads the block that
``rax`` holds at a ``ret``. The binding names are not stored in the binary; the *code symbols* of
the closures are (``camlFoo.g_297`` -> ``g``), exactly the evidence of module fields.

Ref: asmcomp/cmm_helpers.ml (``transl_structure``, combined allocations), closure conversion in
middle_end (functors are functions of their argument modules), docs/02-ocaml5-amd64-abi.md 5, 11.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.core import abi
from src.core.closinfo import decode_closinfo
from src.core.errors import CamleonAnalysisError
from src.core.header import read_header
from src.core.insn import Insn, OpKind
from src.core.memory import MemoryReader
from src.core.modblock import _NO_WRITE, _resolve, _value_of  # shared simulation helpers

W_CLOSURE = "closure"  # a closure (code address in ``code``)
W_IMM = "imm"  # a constant int / immediate
W_STATIC = "static"  # an address in the image (``addr``): constant block, string, closure...
W_BLOCK = "block"  # a block allocated by the body (sub-module of the result)
W_COPY = "copy"  # field ``imm`` of the block returned by the function at ``code`` (a coercion)
W_UNKNOWN = "?"  # computed from the argument / unknown register

_MAX_WORDS = 4096


@dataclass(frozen=True, slots=True)
class FunctorWord:
    """One word of the block a functor returns."""

    kind: str  # W_* constant
    code: int | None = None  # W_CLOSURE: address of the full-application code
    arity: int | None = None  # W_CLOSURE: closinfo arity (negative = tupled)
    addr: int | None = None  # W_STATIC / static W_CLOSURE: the address in the image
    imm: int | None = None  # W_IMM
    words: tuple["FunctorWord", ...] = ()  # W_BLOCK: its words (one level of nesting)


@dataclass(frozen=True, slots=True)
class FunctorShape:
    """The result block of a functor: ``words`` in order, ``alloc_ea`` = the allocating call or
    the ``sub r15`` instruction (``None`` if neither was seen)."""

    words: tuple[FunctorWord, ...]
    tag: int = 0
    ret_ea: int = 0
    alloc_ea: int | None = None

    @property
    def closures(self) -> int:
        return sum(1 for w in self.words if w.kind == W_CLOSURE)

    @property
    def members(self) -> int:
        """Closures plus words copied from another functor's result (a signature coercion)."""
        return sum(1 for w in self.words if w.kind in (W_CLOSURE, W_COPY))


def _static_closure(reader: MemoryReader, ea: int) -> FunctorWord | None:
    """``W_CLOSURE`` for a static closure block at ``ea``, else ``None``."""
    ws = reader.word_size
    try:
        h = read_header(reader, ea)
        if h.tag not in (abi.Tag.CLOSURE, abi.Tag.INFIX):
            return None
        info = decode_closinfo(reader.word(ea + ws))
        code = reader.word(ea + 2 * ws) if info.has_full_app_field else reader.word(ea)
        return FunctorWord(W_CLOSURE, code=code, arity=info.arity, addr=ea)
    except (CamleonAnalysisError, ValueError):
        return None


def _block_header(heap: Mapping[tuple[int, int], tuple | None], ep: int, off: int, ws: int):
    hdr = heap.get((ep, off - ws))
    if hdr is not None and hdr[0] == "imm":
        v = hdr[1] & abi.WORD_MASK
        return v & abi.HEADER_TAG_MASK, v >> abi.HEADER_WOSIZE_SHIFT
    return None


def _word(
    val: tuple | None,
    reader: MemoryReader,
    heap: Mapping[tuple[int, int], tuple | None],
    depth: int = 0,
) -> FunctorWord:
    ws = reader.word_size
    if val is None:
        return FunctorWord(W_UNKNOWN)
    if val[0] == "imm":
        return FunctorWord(W_IMM, imm=val[1])
    if val[0] == "retf":
        return FunctorWord(W_COPY, code=val[1], imm=val[2])
    if val[0] == "addr":
        clo = _static_closure(reader, val[1])
        return clo if clo is not None else FunctorWord(W_STATIC, addr=val[1])
    if val[0] == "alloc":
        hdr = _block_header(heap, val[1], val[2], ws)
        if hdr is None:
            return FunctorWord(W_UNKNOWN)
        tag, wosize = hdr
        if tag == abi.Tag.CLOSURE and wosize >= 2:
            code = heap.get((val[1], val[2]))
            info = heap.get((val[1], val[2] + ws))
            if code is None or code[0] != "addr" or info is None or info[0] != "imm":
                return FunctorWord(W_CLOSURE)
            ci = decode_closinfo(info[1] & abi.WORD_MASK)
            if ci.has_full_app_field:
                full = heap.get((val[1], val[2] + 2 * ws))
                if full is not None and full[0] == "addr":
                    return FunctorWord(W_CLOSURE, code=full[1], arity=ci.arity)
                return FunctorWord(W_CLOSURE, arity=ci.arity)
            return FunctorWord(W_CLOSURE, code=code[1], arity=ci.arity)
        if depth == 0 and tag == 0 and 0 < wosize <= _MAX_WORDS:
            inner = tuple(
                _word(heap.get((val[1], val[2] + k * ws)), reader, heap, depth + 1)
                for k in range(wosize)
            )
            return FunctorWord(W_BLOCK, words=inner)
        return FunctorWord(W_BLOCK)
    return FunctorWord(W_UNKNOWN)


def analyze_functor(
    insns: Sequence[Insn], names: Mapping[int, str], reader: MemoryReader
) -> FunctorShape | None:
    """The block returned by the function ``insns`` (``None`` if it does not return one).

    Straight-line replay: registers are forgotten at branch targets and calls, the allocation
    region (``heap``, keyed by the ``r15`` epoch) is kept, so an allocation made before a
    branch can still be read at the ``ret``. The first ``ret`` whose ``rax`` is an allocated
    tag-0 block with at least one closure word wins.
    """
    ws = reader.word_size
    # branch targets of the body; jumps from the stubs after the last ``ret`` (GC call, stack
    # growth: ``call caml_call_gc; jmp back``) come back to a point whose registers are intact
    last_ret = max((i.ea for i in insns if i.is_ret), default=0)
    targets = {t for i in insns if i.ea < last_ret and (t := i.branch_target) is not None}
    regs: dict[str, tuple | None] = {}
    stack: dict[int, tuple | None] = {}  # spilled values by ``[rsp+disp]`` (frame fixed after the prologue)
    heap: dict[tuple[int, int], tuple | None] = {}
    epoch = 0
    epoch_ea: dict[int, int] = {}
    for ins in insns:
        if ins.ea in targets:
            regs.clear()
        m, ops = ins.mnem, ins.operands
        if m == "ret":
            rax = regs.get("rax")
            if rax is not None and rax[0] == "alloc":
                hdr = _block_header(heap, rax[1], rax[2], ws)
                if hdr is not None and hdr[0] == 0 and 0 < hdr[1] <= _MAX_WORDS:
                    words = tuple(
                        _word(heap.get((rax[1], rax[2] + k * ws)), reader, heap)
                        for k in range(hdr[1])
                    )
                    shape = FunctorShape(words, 0, ins.ea, epoch_ea.get(rax[1]))
                    if shape.members:
                        return shape
            regs.clear()
            continue
        if m == "call":
            regs.clear()
            epoch += 1
            epoch_ea[epoch] = ins.ea
            tgt = ins.branch_target
            if tgt is not None:  # the callee's result: fields of it may be copied into ours
                regs["rax"] = ("ret", ins.ea, tgt)
            continue
        if ins.is_branch:
            if not ins.is_jcc:
                regs.clear()
            continue
        if m == "mov" and len(ops) == 2:
            dst, src = ops
            if dst.kind is OpKind.REG:
                base = regs.get(src.base) if src.kind is OpKind.MEM and src.base else None
                regs[dst.reg] = _value_of(src, regs)
                if src.kind is OpKind.MEM and src.base == "rsp" and not src.index:
                    regs[dst.reg] = stack.get(src.disp)
                    continue
                if src.kind is OpKind.MEM and base is not None and base[0] == "alloc" and not src.index:
                    regs[dst.reg] = heap.get((base[1], base[2] + src.disp))  # read back a stored word
                    continue
                if (
                    base is not None and base[0] == "ret" and not src.index
                    and src.disp % ws == 0 and src.disp >= 0
                ):  # field of a callee's result block
                    regs[dst.reg] = ("retf", base[2], src.disp // ws)
            elif dst.kind is OpKind.MEM:
                if dst.base == "rsp" and not dst.index:
                    stack[dst.disp] = _value_of(src, regs)
                    continue
                addr = _resolve(dst, regs)
                if addr is not None and addr[0] == "alloc":
                    heap[(addr[1], addr[2])] = _value_of(src, regs)
            continue
        if m == "lea" and len(ops) == 2 and ops[0].kind is OpKind.REG:
            src = ops[1]
            if src.kind is OpKind.MEM and src.base == "r15" and not src.index:
                regs[ops[0].reg] = ("alloc", epoch, src.disp)
            else:
                regs[ops[0].reg] = _resolve(src, regs)
            continue
        if m in ("add", "sub") and len(ops) == 2 and ops[0].kind is OpKind.REG:
            dst, src = ops
            cur = regs.get(dst.reg)
            if cur is not None and src.kind is OpKind.IMM:
                d = src.imm if m == "add" else -src.imm
                regs[dst.reg] = (
                    ("addr", cur[1] + d) if cur[0] == "addr"
                    else ("alloc", cur[1], cur[2] + d) if cur[0] == "alloc"
                    else ("imm", cur[1] + d) if cur[0] == "imm"
                    else None
                )  # fmt: skip
            else:
                regs[dst.reg] = None
            if dst.reg == "r15":
                epoch += 1
                epoch_ea[epoch] = ins.ea
            continue
        if m not in _NO_WRITE and ops and ops[0].kind is OpKind.REG:
            regs[ops[0].reg] = None
    return None


__all__ = [
    "W_BLOCK", "W_CLOSURE", "W_COPY", "W_IMM", "W_STATIC", "W_UNKNOWN", "FunctorShape", "FunctorWord",
    "analyze_functor",
]  # fmt: skip
