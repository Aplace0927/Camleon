"""OCaml value/header types and the shared "type the header word" step.

Ref: runtime/caml/mlvalues.h (ABI doc section 3). Header decoding lives in
``src.core.header``; this module only registers IDA types and applies them.
"""

from __future__ import annotations

import ida_xref

from src.core import abi
from src.core.header import Header, decode_header, read_header
from src.core.memory import MemoryReader
from src.ida import log, naming, types
from src.ida.reader import IdaReader

HEADER_TYPE = "OCamlBlockHeader"
HEADER_PREFIX = "HDR__"


class OCamlValueType:
    """``typedef int64_t value;`` (registered first in config/types.toml)."""

    @classmethod
    def plugin_initialize(cls) -> bool:
        return types.ensure_value_typedef()


class OCamlBlockHeader:
    """IDA bitfield struct for a block header word (mlvalues.h Make_header)."""

    @classmethod
    def plugin_initialize(cls) -> bool:
        if IdaReader().word_size == 8:
            word_t = "uint64_t"
            wosize_bits = 64 - abi.HEADER_WOSIZE_SHIFT  # 54, incl. reserved bits
        else:
            word_t = "uint32_t"
            wosize_bits = 32 - abi.HEADER_WOSIZE_SHIFT
        return types.ensure_struct(
            HEADER_TYPE,
            [
                f"{word_t} tag : {abi.HEADER_TAG_BITS}",
                f"{word_t} color : {abi.HEADER_COLOR_BITS}",
                f"{word_t} wosize : {wosize_bits}",
            ],
        )

    @classmethod
    def parse_header(cls, header_value: int) -> Header:
        """Delegates to :func:`src.core.header.decode_header`."""
        return decode_header(header_value)

    @classmethod
    def parse_header_of(cls, ea: int, reader: MemoryReader | None = None) -> Header:
        """Header of the block whose first field is at ``ea`` (header at ``ea - word_size``)."""
        return read_header(reader or IdaReader(), ea)


def header_ea(obj_ea: int, word_size: int | None = None) -> int:
    """Address of the header word of the object at ``obj_ea``."""
    return obj_ea - (word_size if word_size is not None else IdaReader().word_size)


def apply_block_header(obj_ea: int, obj_name: str | None = None, word_size: int | None = None) -> bool:
    """Type the header word as OCamlBlockHeader, name it ``HDR__<name>`` and add a dref.

    The name step never overrides user names (C6); only the typing result is returned.
    """
    ws = word_size if word_size is not None else IdaReader().word_size
    hdr = obj_ea - ws
    ok = types.apply_named_type(hdr, HEADER_TYPE)
    if obj_name:
        naming.set_header_name(obj_ea, obj_name, ws)
    ida_xref.add_dref(obj_ea, hdr, ida_xref.dr_I)
    if not ok:
        log.warn(f"cannot type header at {log.fmt_ea(hdr)}")
    return ok


def block_name(ea: int) -> str:
    """Current name at ``ea``, or ``""`` if unnamed or only IDA's dummy name (``unk_...``)."""
    return naming.current_name(ea)
