"""Type propagation decisions (WP2.6): which Hex-Rays locals are OCaml values / closures.

Pure facts-to-decision logic, no ``ida_*``. The IDA side (``src.modules.infer_apply``) feeds it
what Camleon already knows (frametables, closure blocks) and applies the answer to lvars from
Hex-Rays hooks. Three sources:

1. **GC roots** (:func:`root_slots`, :func:`plan_value_lvars`): a stack word that the frametable
   lists as a live root at some call site is an OCaml ``value``. The frametable gives offsets
   relative to ``rsp`` at the call; Hex-Rays lvars live at ``stkoff`` in a virtual frame whose
   bottom is ``mba.stacksize`` below the entry ``rsp``; both reduce to the offset from the
   *entry* ``rsp`` (the address of the return address), which is what is compared.
2. **Closure environments** (:class:`ClosureShape`, :func:`env_type_name`, :func:`env_block`): the
   ``env`` parameter of a function that belongs to a closure block points at that block (at the
   function's own start for infix members), so it is typed with the struct of the block. For a
   single-function block this is *the same struct name and layout* the data-section typing
   (WP1.1) uses, ``OCamlClosure_a<arity>_w<wosize>``.
3. **Closure callees** (:func:`is_callee_type_weak`): variables applied with ``APPLY`` are
   closures (``OCamlClosure *``).

Ref: ABI doc sections 4 and 9; runtime/caml/frame_descriptors.h; asmcomp/cmm_helpers.ml.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from src.core import abi
from src.core.closinfo import Closinfo
from src.core.closure import ClosureBlock, ClosureFn
from src.core.frametable import FrameDescr, RootKind
from src.core.header import Header

# --------------------------------------------------------------------------- 1. GC roots


def entry_offset(rsp_offset: int, frame_size: int) -> int:
    """Offset from the function-entry ``rsp`` of the stack word ``[rsp + rsp_offset]`` seen at a
    call with frame size ``frame_size`` (the descriptor's frame size counts the return address).

    The entry ``rsp`` points at the return address, the call-time ``rsp`` is ``frame_size - 8``
    bytes lower, so the result is negative for locals. Ref: frame_descriptors.h, emit.mlp
    (frame_size = stack_offset + frame_size + 8).
    """
    return rsp_offset - frame_size + abi.WORD_SIZE


def root_slots(descrs: Iterable[FrameDescr]) -> frozenset[int]:
    """Entry-relative offsets of the stack words that are live GC roots at some call site."""
    out: set[int] = set()
    for d in descrs:
        if d.return_to_c:
            continue
        for r in d.live:
            if r.kind is RootKind.STACK:
                out.add(entry_offset(r.offset, d.frame_size))
    return frozenset(out)


class TypeClass(Enum):
    """What Hex-Rays decided a local is, reduced to what matters here."""

    INTEGER = "integer"  # __int64, _QWORD, unsigned __int64 ...
    POINTER = "pointer"  # any pointer
    OTHER = "other"  # float, struct, array, bool, ...


@dataclass(frozen=True, slots=True)
class StackLvar:
    """A stack local as seen from the Hex-Rays hook (``index`` identifies it to the caller)."""

    index: int
    stkoff: int  # mba stack offset
    width: int
    cls: TypeClass
    user_type: bool  # a type set by hand: never touched


def plan_value_lvars(
    lvars: Sequence[StackLvar], stacksize: int, roots: frozenset[int]
) -> list[int]:
    """Indexes of the stack lvars to type as ``value``: one machine word, at a root slot, with a
    weak (integer/pointer) type that was not set by hand."""
    out = []
    for lv in lvars:
        if lv.user_type or lv.width != abi.WORD_SIZE or lv.cls is TypeClass.OTHER:
            continue
        if lv.stkoff - stacksize in roots:
            out.append(lv.index)
    return out


# Phase 2 / S6 ------------------------------------------------------------------------------
# Register roots. At an allocation or poll point (``caml_call_gc``) only r11 is destroyed, so live
# values stay in their registers and the frametable lists them as register roots (odd live offsets,
# ``FrameDescr.reg_roots``). Every other call destroys *all* registers (proc.ml
# destroyed_at_oper), hence register roots occur only at GC points. A Hex-Rays lvar that lives in
# such a register at the point is an OCaml ``value``.


@dataclass(frozen=True, slots=True)
class RegRootSite:
    """A GC point: where control is when the roots are live and which registers hold roots.

    ``point`` is the address of the instruction *before* the GC slow path: for a ``caml_call_gc``
    stub placed after the function's ``ret`` it is the conditional jump into the stub (the stub's
    own address is outside every live range), otherwise the call instruction itself.
    """

    point: int
    regs: frozenset[str]


def reg_roots_of(descrs: Iterable[FrameDescr]) -> list[tuple[FrameDescr, frozenset[str]]]:
    """GC points with register roots: ``(descriptor, names of the registers holding roots)``."""
    out = []
    for d in descrs:
        if d.return_to_c:
            continue
        regs = frozenset(r.reg_name or "" for r in d.live if r.kind is RootKind.REG) - {""}
        if regs:
            out.append((d, regs))
    return out


@dataclass(frozen=True, slots=True)
class RegLvar:
    """A register local as seen from the Hex-Rays hook: where it lives and the address hull of
    its microcode references (definitions and uses)."""

    index: int
    reg: str  # canonical name of the full register: "rax", "rbx", ...
    width: int
    cls: TypeClass
    user_type: bool
    first: int  # lowest / highest instruction address that defines or uses it
    last: int


def plan_register_roots(lvars: Sequence[RegLvar], sites: Sequence[RegRootSite]) -> list[int]:
    """Indexes of the register lvars to type as ``value``.

    Conservative: for a register root ``R`` at a site, the lvar is chosen only when it is the
    *only* lvar located in ``R`` whose hull contains the site's point (any other lvar in ``R``
    there, eligible or not, makes the answer ambiguous). A chosen lvar must be one machine word
    with an integer type that was not set by hand: a pointer-typed one (``value *`` from an
    ``CAML_ALLOC`` result, a typed struct pointer) says more than ``value`` does. Sound reasons to skip: two
    variables sharing the register around the point, or a point outside every hull (code layout
    that is not linear, so liveness cannot be read off the addresses).
    """
    chosen: set[int] = set()
    for site in sites:
        for reg in site.regs:
            cover = [lv for lv in lvars if lv.reg == reg and lv.first <= site.point <= lv.last]
            if len(cover) != 1:
                continue
            lv = cover[0]
            if lv.user_type or lv.width != abi.WORD_SIZE or lv.cls is not TypeClass.INTEGER:
                continue
            chosen.add(lv.index)
    return sorted(chosen)


# --------------------------------------------------------------------------- 2. environments


@dataclass(frozen=True, slots=True)
class ClosureShape:
    """Everything that decides the layout of a closure block: arities (signed, in word order)
    of its functions and the wosize. Codes, closinfo ``startenv`` and the environment follow."""

    arities: tuple[int, ...]
    wosize: int

    def __post_init__(self) -> None:
        if not self.arities:
            raise ValueError("closure shape without functions")


def _fn_words(arity: int) -> int:
    """Words of one function entry: code, closinfo and, unless arity 1, the full-app pointer."""
    return 2 + (0 if arity == 1 else 1)


def fn_offsets(shape: ClosureShape) -> tuple[int, ...] | None:
    """Word offset of each function inside the block (an infix header precedes functions 1..).

    ``None`` when the shape cannot be a block (functions overrun ``wosize``).
    """
    offs: list[int] = []
    pos = 0
    for i, a in enumerate(shape.arities):
        if i:
            pos += 1  # infix header
        offs.append(pos)
        pos += _fn_words(a)
    return tuple(offs) if pos <= shape.wosize else None


def shape_from_block(block: ClosureBlock) -> ClosureShape:
    return ClosureShape(tuple(f.closinfo.arity for f in block.funcs), block.header.wosize)


def shape_from_offsets(
    arities_by_offset: Sequence[tuple[int, int]], wosize: int
) -> ClosureShape | None:
    """Shape from ``[(offset_words, arity)]`` (heap closures); ``None`` when the offsets do not
    follow the layout rules, e.g. because a function of the block was not decoded."""
    pairs = sorted(arities_by_offset)
    if not pairs:
        return None
    try:
        shape = ClosureShape(tuple(a for _, a in pairs), wosize)
    except ValueError:
        return None
    offs = fn_offsets(shape)
    if offs is None or offs != tuple(o for o, _ in pairs):
        return None
    return shape


def _arity_tag(arity: int) -> str:
    return f"t{-arity}" if arity < 0 else f"a{arity}"


def env_type_name(shape: ClosureShape, k: int = 0) -> str:
    """Struct name of the closure block as seen from function ``k`` (C5: encodes the shape).

    ``k == 0``: exactly the names of the data-section structs, ``OCamlClosure_a<n>_w<w>`` /
    ``OCamlClosureSet_w<w>_<signature>`` (``src.modules.closure.closure_struct_name``). A
    function inside a set receives the *tail* of the block starting at its own code word:
    ``OCamlClosureSet_w<w>_<signature>_f<k>``.
    """
    w = shape.wosize
    if len(shape.arities) == 1:
        return f"OCamlClosure_{_arity_tag(shape.arities[0])}_w{w}"
    base = f"OCamlClosureSet_w{w}_{''.join(_arity_tag(a) for a in shape.arities)}"
    return base if k == 0 else f"{base}_f{k}"


def env_block(shape: ClosureShape, k: int = 0) -> ClosureBlock | None:
    """A synthetic :class:`ClosureBlock` describing the memory the ``env`` pointer of function
    ``k`` addresses (everything from that function's code word to the end of the block).

    It feeds ``closure.closure_struct_fields`` unchanged, so the layout of ``k == 0`` is the one
    of the static closures by construction. Codes are 0, the environment words are 0 (only the
    *count* is used).
    """
    offs = fn_offsets(shape)
    if offs is None or not 0 <= k < len(shape.arities):
        return None
    last = len(shape.arities) - 1
    env_start = offs[last] + _fn_words(shape.arities[last])
    base = offs[k]
    funcs = []
    for i in range(k, len(shape.arities)):
        a = shape.arities[i]
        funcs.append(
            ClosureFn(
                offs[i] - base,
                0,
                Closinfo(a, env_start - offs[i]),
                None if a == 1 else 0,
            )
        )
    wos = shape.wosize - base
    return ClosureBlock(
        0,
        Header(abi.Tag.CLOSURE, abi.COLOR_STATIC, wos),
        tuple(funcs),
        env_start - base,
        tuple(0 for _ in range(shape.wosize - env_start)),
    )


def env_word_count(shape: ClosureShape) -> int:
    """Number of captured words (environment) of the block."""
    offs = fn_offsets(shape)
    if offs is None:
        return 0
    return shape.wosize - (offs[-1] + _fn_words(shape.arities[-1]))


# --------------------------------------------------------------------------- 3. closures


def is_callee_type_weak(cls: TypeClass, is_closure_ptr: bool) -> bool:
    """May a variable that is applied as a closure be retyped ``OCamlClosure *``?

    Weak = integer or pointer type that is not already our closure pointer type.
    """
    return cls is not TypeClass.OTHER and not is_closure_ptr


__all__ = [
    "ClosureShape", "StackLvar", "TypeClass", "entry_offset", "env_block", "env_type_name",
    "env_word_count", "fn_offsets", "is_callee_type_weak", "plan_value_lvars", "root_slots",
    "RegLvar", "RegRootSite", "plan_register_roots", "reg_roots_of",
    "shape_from_block", "shape_from_offsets",
]  # fmt: skip
