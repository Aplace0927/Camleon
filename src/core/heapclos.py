"""Closures built at run time: decode them from the inline allocation sequence (WP2.1).

``fun x -> x + n`` (``make_adder``), eta-functions of partial applications, functor results and
local functions with free variables are allocated by the code that creates them, not stored in
the data section. The compiler writes the whole block with immediates and ``lea``/``mov``:

    sub r15, 32 ; cmp r15,[r14] ; jb gc
    lea rbx, [r15+8]
    mov qword [rbx-8], 0xCF7              ; header: wosize 3, tag 247 (Closure_tag)
    lea rdi, camlS02_closures_fun_474     ; code pointer (or ``mov rdi, [got]``)
    mov [rbx], rdi
    mov rdi, 0x100000000000005            ; closinfo: arity 1, startenv 2
    mov [rbx+8], rdi
    mov [rbx+16], rax                     ; environment

This module replays the stores of one allocation into a sparse image and decodes the closure
with :func:`src.core.closure.decode_closure`, so layout rules (full-application word, infix
headers, env start) live in one place. Pure: no ``ida_*``.

Ref: asmcomp/cmm_helpers.ml (make_closure_block, alloc_closure_header, infix headers),
asmcomp/amd64/emit.mlp Ialloc, ABI doc sections 4 and 11.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.core import abi
from src.core.closure import decode_closure, entry_points
from src.core.errors import CamleonAnalysisError
from src.core.header import decode_header
from src.core.insn import Insn, OpKind
from src.core.patterns import Kind, Match

_MAX_BODY_INSNS = 96  # same cap as patterns._MAX_BODY_INSNS
_BASE = 1 << 40  # synthetic address of allocation offset 0 in the sparse image
# Instructions whose first operand is not (only) written.
_NO_DEF = frozenset({"cmp", "test", "push", "nop", "jmp", "call", "ret", "ucomisd", "comisd"})

ReadWord = Callable[[int], int | None]


@dataclass(frozen=True, slots=True)
class HeapFn:
    """One function of a closure allocated at run time."""

    entry: int  # real code address (full-application pointer if the block has one)
    arity: int  # signed (negative = tupled)
    has_env: bool  # the block has environment words
    offset_words: int  # position of the function inside the block
    wosize: int  # words of the whole block


@dataclass(frozen=True, slots=True)
class HeapClosure:
    """A Closure_tag block found in an allocation sequence."""

    header_ea: int  # the ``mov [..-8], hdr`` instruction
    funcs: tuple[HeapFn, ...]


class _Image:
    """Sparse allocation image implementing the ``MemoryReader`` subset ``decode_closure`` uses."""

    word_size = abi.WORD_SIZE

    def __init__(self, words: dict[int, int]) -> None:
        self._words = words

    def word(self, ea: int) -> int:
        return self._words.get(ea - _BASE, 0)


def _imm_of(ins: Insn, idx: int) -> int | None:
    op = ins.op(idx)
    return (op.imm & abi.WORD_MASK) if op is not None and op.kind is OpKind.IMM else None


def _is_abs_mem(op) -> bool:  # type: ignore[no-untyped-def]
    return (
        op is not None
        and op.kind is OpKind.MEM
        and op.target is not None
        and not op.index
        and op.base in ("", "rip")
    )


def _scan_stores(
    insns: Sequence[Insn], start: int, dst: str, read_word: ReadWord | None
) -> tuple[dict[int, int], dict[int, int]]:
    """Replay the initialising stores after ``lea dst,[r15+8]``.

    Returns ``(words, store_ea)``: allocation offset (relative to the new r15, so the first
    header is at 0) -> stored 64-bit value, and the same keys -> address of the storing insn.
    Only stores of immediates / link-time constants are kept (unknown values are absent).
    """
    off: dict[str, int] = {dst: abi.HEADER_SIZE}  # reg -> offset of the pointer it holds
    const: dict[str, int] = {}  # reg -> known 64-bit value
    words: dict[int, int] = {}
    where: dict[int, int] = {}
    for k in range(start, min(len(insns), start + _MAX_BODY_INSNS)):
        ins = insns[k]
        if ins.is_branch or not off:
            break
        m, o0, o1 = ins.mnem, ins.op(0), ins.op(1)
        if o0 is None:
            continue
        if o0.kind is OpKind.MEM:  # store
            if m != "mov" or o0.base not in off or o0.index or o0.size not in (0, abi.WORD_SIZE):
                continue
            addr = off[o0.base] + o0.disp
            val = _imm_of(ins, 1)
            if val is None and o1 is not None and o1.kind is OpKind.REG:
                val = const.get(o1.reg)
            if val is not None:
                words[addr] = val
                where[addr] = ins.ea
            else:  # a store of something unknown overwrites an earlier constant at that slot
                words.pop(addr, None)
            continue
        if o0.kind is not OpKind.REG:
            continue
        r = o0.reg
        if m == "mov" and o1 is not None:
            imm = _imm_of(ins, 1)
            if imm is not None:
                const[r] = imm
                off.pop(r, None)
                continue
            if o1.kind is OpKind.REG:  # register copy
                if o1.reg in const:
                    const[r] = const[o1.reg]
                else:
                    const.pop(r, None)
                if o1.reg in off:
                    off[r] = off[o1.reg]
                else:
                    off.pop(r, None)
                continue
            if _is_abs_mem(o1) and read_word is not None:  # ``mov rdi, [got slot]``
                w = read_word(o1.target)  # type: ignore[arg-type]
                if w is not None:
                    const[r] = w & abi.WORD_MASK
                else:
                    const.pop(r, None)
                off.pop(r, None)
                continue
        elif m == "lea" and o1 is not None and o1.kind is OpKind.MEM:
            if o1.base in off and not o1.index:
                off[r] = off[o1.base] + o1.disp
                const.pop(r, None)
                continue
            if _is_abs_mem(o1) and o1.disp == 0:  # ``lea rdi, symbol``
                const[r] = o1.target & abi.WORD_MASK  # type: ignore[operator]
                off.pop(r, None)
                continue
        elif m in ("add", "sub") and r in off and (imm := _imm_of(ins, 1)) is not None:
            off[r] += _signed(imm) if m == "add" else -_signed(imm)
            continue
        if m not in _NO_DEF:
            off.pop(r, None)
            const.pop(r, None)
    return words, where


def _signed(v: int) -> int:
    v &= abi.WORD_MASK
    return v - (1 << 64) if v >> 63 else v


def _index_at(insns: Sequence[Insn], ea: int) -> int | None:
    lo, hi = 0, len(insns)
    while lo < hi:
        mid = (lo + hi) // 2
        if insns[mid].ea < ea:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(insns) and insns[lo].ea == ea else None


def decode_stored_closures(
    words: dict[int, int], where: dict[int, int]
) -> list[HeapClosure]:
    """Closure blocks (tag 247, colour 0) whose header word is in ``words`` (offset -> value)."""
    out: list[HeapClosure] = []
    image = _Image(words)
    for addr, val in sorted(words.items()):
        h = decode_header(val)
        if h.tag != abi.Tag.CLOSURE or h.color != 0 or h.wosize < 2:
            continue
        try:
            block = decode_closure(image, _BASE + addr + abi.HEADER_SIZE)
        except (CamleonAnalysisError, ValueError):
            continue
        funcs: list[HeapFn] = []
        for fn, entry in zip(block.funcs, entry_points(block)):
            if entry:
                funcs.append(
                    HeapFn(entry, fn.closinfo.arity, bool(block.env), fn.offset_words, h.wosize)
                )
        if funcs:
            out.append(HeapClosure(where.get(addr, 0), tuple(funcs)))
    return out


def find_heap_closures(
    insns: Sequence[Insn],
    matches: Sequence[Match],
    read_word: ReadWord | None = None,
) -> list[HeapClosure]:
    """Closures built by the allocation sequences in ``matches`` (``ALLOC_INLINE``/``ALLOC_CALL``).

    ``insns`` is the function (ea-sorted); ``matches`` the pattern matches of
    :func:`src.core.patterns.find_all`. ``read_word(ea)`` resolves ``mov reg, [got slot]``
    loads (return ``None`` when unknown); without it only ``lea``/immediates give code pointers.
    """
    out: list[HeapClosure] = []
    for m in matches:
        if m.kind not in (Kind.ALLOC_INLINE, Kind.ALLOC_CALL):
            continue
        dst = m.params.get("dst") or ""
        if not dst:
            continue
        nxt = _index_at(insns, m.end_ea)
        if nxt is None:
            continue
        words, where = _scan_stores(insns, nxt, dst, read_word)
        out.extend(decode_stored_closures(words, where))
    return out
