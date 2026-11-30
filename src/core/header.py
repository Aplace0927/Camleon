"""Block header encode/decode. Ref: runtime/caml/mlvalues.h, shared_heap.h (ABI doc section 3)."""

from __future__ import annotations

from dataclasses import dataclass

from src.core import abi
from src.core.memory import MemoryReader


@dataclass(frozen=True, slots=True)
class Header:
    tag: int
    color: int
    wosize: int

    @property
    def is_static(self) -> bool:
        # shared_heap.h: NOT_MARKABLE colour => statically allocated
        return self.color == abi.COLOR_STATIC

    @property
    def tag_enum(self) -> abi.Tag | None:
        try:
            return abi.Tag(self.tag)
        except ValueError:
            return None

    @property
    def size_bytes(self) -> int:
        return self.wosize * abi.WORD_SIZE

    @property
    def is_scannable(self) -> bool:
        # mlvalues.h: tags < No_scan_tag are scanned by the GC
        return self.tag < abi.NO_SCAN_TAG


def decode_header(value: int) -> Header:
    """Split a header word. Ref: mlvalues.h Tag_hd / Color_hd / Wosize_hd."""
    value &= abi.WORD_MASK
    return Header(
        tag=value & abi.HEADER_TAG_MASK,
        color=(value & abi.HEADER_COLOR_MASK) >> abi.HEADER_COLOR_SHIFT,
        wosize=value >> abi.HEADER_WOSIZE_SHIFT,
    )


def encode_header(wosize: int, tag: int, color: int = 0) -> int:
    """Build a header word. Ref: mlvalues.h Make_header."""
    return (
        (wosize << abi.HEADER_WOSIZE_SHIFT)
        | (color << abi.HEADER_COLOR_SHIFT)
        | (tag << abi.HEADER_TAG_SHIFT)
    )


def read_header(reader: MemoryReader, obj_ea: int) -> Header:
    """Header of the block whose first field is at ``obj_ea``."""
    return decode_header(reader.word(obj_ea - reader.word_size))


def is_plausible_static_header(h: Header, max_wosize: int = 1 << 20) -> bool:
    """Heuristic: static (colour 3), non-empty, size bounded. Any tag 0..255 is valid."""
    return h.is_static and 0 < h.wosize <= max_wosize
