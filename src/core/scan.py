"""Header-based scanner for statically allocated OCaml blocks (pure, no IDA).

Ref: ABI doc section 3 (header, ``color == 3`` = NOT_MARKABLE = static data), section 5
(static data layout), section 11 (``strip`` drops the local ``camlX.<n>`` labels, so static
objects must be found by *header*, not by name).

Static blocks are emitted back to back as ``header word; field 0; field 1; ...`` with the
header 8-aligned. The scanner walks the range word by word, accepts a word as a header when
it passes a cheap filter (colour 3, ``wosize >= 1``, block fits in the range) *and* the block
body passes a per-tag structural check, then jumps over the whole accepted block (fields
are never re-interpreted as headers). Rejected words advance by one word.

Per-tag acceptance rules (every rule exists to kill false positives seen on stripped
segment-wide scans, where tags 20/37/77/172 used to be accepted):

* tags 244 (Forcing), 245 (Cont), 249 (Infix), 251 (Abstract): never static. Forcing/Cont
  exist only at run time, Infix only inside a closure block, and ocamlopt never emits
  Abstract_tag constants.
* 247 Closure: :func:`src.core.closure.decode_closure` succeeds (closinfo bit 0, startenv,
  infix chain) and every code pointer is non-null (and in ``pointer_ranges`` when given).
* 252 String: last byte < word size and all padding bytes between content and last byte zero.
* 253 Double: ``wosize == 1``.
* 254 Double_array: any ``wosize >= 1`` (contents are arbitrary doubles; the colour-3 header
  of an *even, non-8-aligned* tag byte cannot come from a value, so it is rarely noise).
* 255 Custom: ``wosize >= 2`` and field 0 (the ops pointer) is a plausible pointer.
* 246 Lazy / 250 Forward: ``wosize == 1`` and the field is a tagged int or a pointer.
* 0..243 and 248 (Object): every field is a tagged int (odd), ``0``, or an 8-aligned pointer
  into ``pointer_ranges`` (default: unconstrained, ``0x1000 <= p < 2**47``). A pointer that
  lands inside the scanned range must point at a block start: the word before it is a
  colour-3 header or an infix header. ``wosize`` is capped at ``max_wosize``. Tag 0 blocks
  also cover module blocks (fields are ``1`` until ``camlX.entry`` runs), tuples, lists,
  records, constant-constructor-with-arguments variants, and static arrays.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from src.core import abi
from src.core.closure import decode_closure
from src.core.errors import CamleonAnalysisError
from src.core.header import Header, decode_header
from src.core.memory import MemoryReader

# Tags that never occur as top-level static blocks (see module docstring).
NEVER_STATIC_TAGS = frozenset({
    abi.Tag.FORCING, abi.Tag.CONT, abi.Tag.INFIX, abi.Tag.ABSTRACT,
})  # fmt: skip

DEFAULT_MAX_WOSIZE = 1 << 20
_CHUNK_WORDS = 1 << 13
_PTR_MIN = 0x1000
_PTR_MAX = 1 << 47


@dataclass(frozen=True, slots=True)
class Candidate:
    """An accepted static block: ``ea`` is the first field, the header is at ``ea - word``."""

    ea: int
    header: Header
    word_size: int = abi.WORD_SIZE

    @property
    def tag(self) -> int:
        return self.header.tag

    @property
    def wosize(self) -> int:
        return self.header.wosize

    @property
    def header_ea(self) -> int:
        return self.ea - self.word_size

    @property
    def end(self) -> int:
        """First address after the block."""
        return self.ea + self.header.wosize * self.word_size


class _Words:
    """Chunked word reads with a one-chunk cache; unmapped words read as 0."""

    def __init__(self, reader: MemoryReader, lo: int, hi: int) -> None:
        self._r = reader
        self._ws = reader.word_size
        self._lo = lo
        self._hi = hi
        self._base = -1
        self._vals: tuple[int, ...] = ()
        self._fmt = {8: "Q", 4: "I"}[self._ws]

    def get(self, ea: int) -> int:
        ws = self._ws
        if not (self._base <= ea < self._base + len(self._vals) * ws):
            self._load(ea)
        i = (ea - self._base) // ws
        return self._vals[i] if 0 <= i < len(self._vals) else 0

    def _load(self, ea: int) -> None:
        ws = self._ws
        base = ea - (ea - self._lo) % (_CHUNK_WORDS * ws)  # chunks aligned to the range start
        n = min(_CHUNK_WORDS, max(1, (self._hi - base) // ws))
        ea = base
        self._base = base
        try:
            raw = self._r.bytes(ea, n * ws)
            self._vals = struct.unpack(f"<{n}{self._fmt}", raw)
        except (CamleonAnalysisError, ValueError, struct.error):
            vals = []
            for k in range(n):
                try:
                    vals.append(self._r.word(ea + k * ws))
                except (CamleonAnalysisError, ValueError):
                    vals.append(0)
            self._vals = tuple(vals)


def _in_ranges(v: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(lo <= v < hi for lo, hi in ranges)


def scan_static_blocks(
    reader: MemoryReader,
    start: int,
    end: int,
    profile: abi.Profile,
    *,
    pointer_ranges: Sequence[tuple[int, int]] | None = None,
    max_wosize: int = DEFAULT_MAX_WOSIZE,
) -> list[Candidate]:
    """Find statically allocated blocks in ``[start, end)`` by header (colour 3).

    ``pointer_ranges`` lists the address ranges (data and code) object/code pointers may
    point to; ``None`` = only a coarse sanity check. Candidates are returned in address
    order and never overlap. Pure: only reads through ``reader``.
    """
    ws = profile.word_size
    if reader.word_size != ws:
        raise ValueError(f"reader word size {reader.word_size} != profile {ws}")
    # first header must be word aligned; object (first field) = header + ws
    hdr = (start + ws - 1) & ~(ws - 1)
    words = _Words(reader, hdr, end)
    out: list[Candidate] = []
    while hdr + 2 * ws <= end:
        w = words.get(hdr)
        # cheap filter: colour bits == 3 (NOT_MARKABLE)
        if (w & abi.HEADER_COLOR_MASK) >> abi.HEADER_COLOR_SHIFT != abi.COLOR_STATIC:
            hdr += ws
            continue
        h = decode_header(w)
        obj = hdr + ws
        blk_end = obj + h.wosize * ws
        if h.wosize < 1 or h.wosize > max_wosize or blk_end > end:
            hdr += ws
            continue
        if _validate(reader, words, obj, h, start, end, pointer_ranges) and not _swallows(
            reader, words, hdr, blk_end, h, start, end, pointer_ranges
        ):
            out.append(Candidate(obj, h, ws))
            hdr = blk_end
        else:
            hdr += ws
    return out


def _swallows(
    reader: MemoryReader,
    words: _Words,
    hdr: int,
    blk_end: int,
    h: Header,
    start: int,
    end: int,
    ranges: Sequence[tuple[int, int]] | None,
) -> bool:
    """True if an outer candidate contains a *strongly validated* inner header.

    Ints, pointers and string bytes can mimic a colour-3 header, and zero/int-heavy
    regions (e.g. frametables) then look like one huge block that would hide the real
    blocks inside. A genuine non-closure block never contains a fully valid closure or
    custom block, so such a candidate is a false positive. Closures are exempt (their
    interior holds infix headers, colour 0).
    """
    if h.tag == abi.Tag.CLOSURE:
        return False
    ws = reader.word_size
    for q in range(hdr + ws, blk_end - ws, ws):
        w = words.get(q)
        if (w & abi.HEADER_COLOR_MASK) >> abi.HEADER_COLOR_SHIFT != abi.COLOR_STATIC:
            continue
        ih = decode_header(w)
        if ih.tag not in (abi.Tag.CLOSURE, abi.Tag.CUSTOM) or ih.wosize < 2:
            continue
        if _validate(reader, words, q + ws, ih, start, end, ranges):
            return True
    return False


def _plausible_ptr(v: int, ranges: Sequence[tuple[int, int]] | None) -> bool:
    if ranges is not None:
        return _in_ranges(v, ranges)
    return _PTR_MIN <= v < _PTR_MAX


def _field_ok(
    words: _Words,
    v: int,
    ws: int,
    start: int,
    end: int,
    ranges: Sequence[tuple[int, int]] | None,
) -> bool:
    """A scannable field: tagged int, 0, or a pointer to a block start."""
    if v & 1 or v == 0:
        return True
    if v & (ws - 1) or not _plausible_ptr(v, ranges):
        return False
    if start + ws <= v < end:
        # inside the scanned (pure OCaml static) range: must point at a block start
        pre = decode_header(words.get(v - ws))
        return pre.color == abi.COLOR_STATIC or pre.tag == abi.Tag.INFIX
    return True


def _validate(
    reader: MemoryReader,
    words: _Words,
    obj: int,
    h: Header,
    start: int,
    end: int,
    ranges: Sequence[tuple[int, int]] | None,
) -> bool:
    ws = reader.word_size
    tag = h.tag
    n = h.wosize
    if tag in NEVER_STATIC_TAGS:
        return False
    if tag == abi.Tag.CLOSURE:
        try:
            block = decode_closure(reader, obj)
        except (CamleonAnalysisError, ValueError):
            return False
        for fn in block.funcs:
            if fn.code == 0 or not (fn.code < _PTR_MAX):
                return False
            if ranges is not None and not _in_ranges(fn.code, ranges):
                return False
        return True
    if tag == abi.Tag.STRING:
        total = n * ws
        last = reader.byte(obj + total - 1)
        if last >= ws:
            return False
        length = total - 1 - last
        pad = reader.bytes(obj + length, total - length - 1) if total - length - 1 else b""
        return not any(pad)
    if tag == abi.Tag.DOUBLE:
        return n == 1
    if tag == abi.Tag.DOUBLE_ARRAY:
        return True
    if tag == abi.Tag.CUSTOM:
        if n < 2:
            return False
        ops = words.get(obj)
        # A custom block always has a ``custom_operations*``: 0 or a tiny value is string/table
        # data that merely looks like a header (``\xff\xff`` bytes), even when a segment
        # mapping the ELF header makes 0 fall inside ``ranges`` (N13).
        return ops >= _PTR_MIN and not ops & (ws - 1) and _plausible_ptr(ops, ranges)
    if tag in (abi.Tag.LAZY, abi.Tag.FORWARD):
        return n == 1 and _field_ok(words, words.get(obj), ws, start, end, ranges)
    # 0..243 structured blocks, 248 Object
    if tag == abi.Tag.OBJECT and n < 2:
        return False
    for i in range(n):
        if not _field_ok(words, words.get(obj + i * ws), ws, start, end, ranges):
            return False
    return True
