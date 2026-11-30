"""Plan code repairs from frametable return addresses (pure, no IDA).

Every non-return-to-C frame descriptor is ground truth for "a call instruction ends exactly at
``retaddr``" (runtime/caml/frame_descriptors.h: the descriptor is keyed by the address the call
returns to; asmcomp/amd64/emit.mlp records it right after the ``call``). IDA sometimes turns the
bytes around such an address into ``dq``/``db`` data or into misaligned code (typically after an
unconditional ``jmp`` / ``caml_raise_exn`` tail), so the function is truncated for Hex-Rays.

Planning is *segment* based. Two consecutive frametable return addresses ``lo < hi`` are both
true instruction boundaries, and the bytes between them are code only (a call's return address is
the very next instruction; ocamlopt emits no data inside a function body). A linear decode from
``lo`` is therefore the real instruction sequence when it lands exactly on ``hi`` and its last
instruction is a call. :func:`plan_segment` performs that sweep through a ``decode`` callback
(IDA's decoder in the adapter, a table in tests) and compares it with the items IDA currently
has. When no sweep is possible (data really sits between the two anchors) :func:`island_call`
falls back to recovering the call instruction alone: the start is found by trying the call
encodings of ``abi.CALL_LEN_CANDIDATES`` and requiring the decoded instruction to be a call that
ends exactly at the return address.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from src.core import abi

# Longest stretch swept between two anchors. Real OCaml code has a call every few dozen bytes;
# a bigger gap means the anchors are in unrelated places (other section, runtime code).
MAX_GAP = 4096


class ItemKind(Enum):
    CODE = "code"
    DATA = "data"
    ALIGN = "align"  # IDA ``align`` padding directive
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Item:
    """One IDA item (head) as the adapter sees it."""

    ea: int
    size: int
    kind: ItemKind

    @property
    def end(self) -> int:
        return self.ea + self.size


@dataclass(frozen=True, slots=True)
class Decoded:
    """Result of decoding one instruction at some address."""

    size: int
    is_call: bool
    is_nop: bool = False


Decode = Callable[[int], Decoded | None]


class AnchorState(Enum):
    OK = "ok"  # a call item ends at the return address
    NOT_CODE = "not code"  # the byte before the return address is data / unexplored
    MISALIGNED = "misaligned"  # code item covers it but does not end there / is no call
    NO_FUNCTION = "no function"  # fine code, but no function owns it


def anchor_state(item: Item | None, is_call: bool, retaddr: int, in_function: bool) -> AnchorState:
    """State of a return address. ``item`` is the item that covers ``retaddr - 1``."""
    if item is None or item.kind is not ItemKind.CODE:
        return AnchorState.NOT_CODE
    if item.end != retaddr or not is_call:
        return AnchorState.MISALIGNED
    return AnchorState.OK if in_function else AnchorState.NO_FUNCTION


@dataclass(frozen=True, slots=True)
class Segment:
    lo: int
    hi: int

    @property
    def size(self) -> int:
        return self.hi - self.lo


def build_segments(
    anchors: Sequence[int],
    bad: Iterable[int],
    points: Iterable[int] = (),
    max_gap: int = MAX_GAP,
) -> tuple[list[Segment], list[int]]:
    """Segments to examine: around the bad anchors and around the suspect ``points``.

    For a bad anchor of the sorted ``anchors``: ``(prev, bad)`` and ``(bad, next)``. For a suspect
    point (an address holding junk in the middle of code, e.g. a ``dq`` item): the segment between
    the anchor at or before it and the first anchor after it. Segments longer than ``max_gap`` are
    dropped.

    Returns ``(segments, unreachable)``; ``unreachable`` are the bad anchors (and points) that no
    segment ends at, candidates for :func:`island_call` (anchors only)."""
    a = sorted(set(anchors))
    pos = {x: i for i, x in enumerate(a)}
    wanted: set[tuple[int, int]] = set()
    unreachable: list[int] = []
    for r in sorted(set(bad)):
        i = pos.get(r)
        if i is None:
            unreachable.append(r)
            continue
        reached = False
        if i > 0 and r - a[i - 1] <= max_gap:
            wanted.add((a[i - 1], r))
            reached = True
        if i + 1 < len(a) and a[i + 1] - r <= max_gap:
            wanted.add((r, a[i + 1]))
        if not reached:
            unreachable.append(r)
    for p in sorted(set(points)):
        k = bisect_right(a, p)
        if 0 < k < len(a) and a[k] - a[k - 1] <= max_gap:
            wanted.add((a[k - 1], a[k]))
    return [Segment(lo, hi) for lo, hi in sorted(wanted)], unreachable


def sweep(lo: int, hi: int, decode: Decode) -> list[tuple[int, Decoded]] | None:
    """Linear decode of ``[lo, hi)``; ``None`` unless it lands on ``hi`` and ends with a call."""
    out: list[tuple[int, Decoded]] = []
    ea = lo
    while ea < hi:
        d = decode(ea)
        if d is None or d.size <= 0 or ea + d.size > hi:
            return None
        out.append((ea, d))
        ea += d.size
    if ea != hi or not out or not out[-1][1].is_call:
        return None
    return out


class PlanStatus(Enum):
    CONSISTENT = "consistent"  # IDA already has exactly these instructions
    REPAIR = "repair"
    UNSWEEPABLE = "unsweepable"  # no valid linear decode between the two anchors


@dataclass(frozen=True, slots=True)
class SegmentPlan:
    segment: Segment
    status: PlanStatus
    create: tuple[tuple[int, int], ...] = ()  # (ea, size) of instructions to create
    delete: tuple[Item, ...] = ()  # existing items to undefine first

    @property
    def span(self) -> tuple[int, int]:
        """Byte range the repair touches (items to delete may stick out of the segment)."""
        lo = min([self.segment.lo, *(i.ea for i in self.delete)])
        hi = max([self.segment.hi, *(i.end for i in self.delete)])
        return lo, hi


def plan_segment(seg: Segment, decode: Decode, existing: Sequence[Item]) -> SegmentPlan:
    """What to do so that IDA's items of ``seg`` equal the linear decode of its bytes.

    ``existing`` = every item overlapping ``[seg.lo, seg.hi)`` (items may stick out at the ends).
    An item identical to a decoded instruction (same address, same size, code) is kept; every other
    overlapping item is deleted (unexplored bytes aside) and the missing instructions are created."""
    insns = sweep(seg.lo, seg.hi, decode)
    if insns is None:
        return SegmentPlan(seg, PlanStatus.UNSWEEPABLE)
    want = {ea: d.size for ea, d in insns}
    keep = {i.ea for i in existing if i.kind is ItemKind.CODE and want.get(i.ea) == i.size}
    # Padding: an ``align`` item between two instruction boundaries, or a data item whose bytes the
    # sweep decodes as nothing but nops (the ``db 66h, 2Eh, 0Fh, 1Fh, 84h, ...`` between two
    # units), is kept as it is.
    covered: set[int] = set()
    nops = {ea: d.is_nop for ea, d in insns}
    for i in existing:
        if i.kind in (ItemKind.ALIGN, ItemKind.DATA) and i.ea in want and (
            i.end in want or i.end == seg.hi
        ):
            inside = [ea for ea in want if i.ea <= ea < i.end]
            if inside and (i.kind is ItemKind.ALIGN or all(nops[ea] for ea in inside)):
                keep.add(i.ea)
                covered.update(inside)
    delete = tuple(
        i for i in existing if i.ea not in keep and i.kind is not ItemKind.UNKNOWN
    )  # unexplored bytes need no deletion
    create = tuple((ea, d.size) for ea, d in insns if ea not in keep and ea not in covered)
    if not create and not delete:
        return SegmentPlan(seg, PlanStatus.CONSISTENT)
    return SegmentPlan(seg, PlanStatus.REPAIR, create, delete)


def island_call(retaddr: int, decode: Decode) -> list[int]:
    """Start addresses of a call instruction that ends exactly at ``retaddr``, best first.

    Candidate lengths come from ``abi.CALL_LEN_CANDIDATES``; a start is valid when the decoder
    reads a call of exactly that length there. Several valid starts are possible (``E8 rel32`` that
    is also the tail of a longer encoding); the caller takes the first one."""
    starts: list[int] = []
    for n in abi.CALL_LEN_CANDIDATES:
        d = decode(retaddr - n)
        if d is not None and d.is_call and d.size == n:
            starts.append(retaddr - n)
    return starts
