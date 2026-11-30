"""OCaml strings: analysis (pure) and application to the IDB.

Ref: ABI doc section 3 / runtime/str.c caml_string_length: a string (or ``bytes``) block is
``wosize`` words; the last byte of the last word is ``wosize*8 - 1 - length`` and every
byte between the content and that last byte is 0 (padding). OCaml strings are length-based
and may contain NUL bytes; the padding guarantees one 0 byte right after the content (for C
stubs), which is not part of the OCaml value.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

import ida_bytes

from src.core import abi
from src.core.errors import CamleonAnalysisError
from src.core.header import read_header
from src.core.memory import MemoryReader
from src.core.mangling import SymKind, parse_symbol
from src.core.report import ApplyReport
from src.ida import log, naming, types
from src.ida.reader import IdaReader
from src.modules import mlvalue

NAME_PREFIX = "OCamlString_"
MAX_NAME_CHARS = 32
# Cap on the number of content bytes scanned for the printable name part.
_PRINTABLE_SCAN = 4096
_SEPARATORS = frozenset(string.punctuation + string.whitespace)


@dataclass(frozen=True, slots=True)
class OCamlStringModel:
    ea: int
    wosize: int
    length: int  # OCaml string length (without NUL / padding)
    content: bytes
    well_padded: bool

    @property
    def typed_size(self) -> int:
        """Bytes covered by the IDA array: content + the first padding byte (always 0)."""
        return self.length + 1

    @property
    def printable(self) -> str:
        """Leading printable part of the content, punctuation/whitespace as ``_``."""
        out: list[str] = []
        for b in self.content:
            c = chr(b)
            if b < 32 or b > 126:
                break
            out.append("_" if c in _SEPARATORS else c)
        return "".join(out)


def analyze_string(reader: MemoryReader, ea: int) -> OCamlStringModel:
    """Decode the string block at ``ea``. Raises CamleonAnalysisError if malformed."""
    ws = reader.word_size
    header = read_header(reader, ea)
    if header.tag != abi.Tag.STRING:
        raise CamleonAnalysisError(ea, f"not a string block (tag {header.tag})")
    if header.wosize < 1:
        raise CamleonAnalysisError(ea, "string with wosize 0")
    total = header.wosize * ws
    last_byte = reader.byte(ea + total - 1)
    if last_byte >= ws:
        raise CamleonAnalysisError(ea, f"bad string padding byte {last_byte}")
    length = total - 1 - last_byte
    raw = reader.bytes(ea, total)
    # Bytes between the content and the final (count) byte must be 0.
    well_padded = all(b == 0 for b in raw[length : total - 1])
    return OCamlStringModel(ea, header.wosize, length, raw[:length], well_padded)


def string_name(model: OCamlStringModel, orig: str) -> str:
    """``OCamlString_<printable>_<orig|EA>``; idempotent on already-renamed names."""
    if orig.startswith(NAME_PREFIX):
        return orig
    base = orig or f"{model.ea:X}"
    return f"{NAME_PREFIX}{model.printable[:MAX_NAME_CHARS]}_{base}"


def apply_string(
    model: OCamlStringModel, report: ApplyReport | None = None
) -> ApplyReport:
    """Type the string as ``unsigned char[length + 1]`` (content + first, zero padding byte).

    The remaining padding bytes stay outside the array. The OCaml length
    (``model.length``) is stored in a repeatable comment.
    Naming (C6): numeric static-data labels (``camlX.<n>``) carry no meaning and are
    renamed (force) to ``OCamlString_<printable>_<orig>``; any other OCaml symbol is kept
    and the information goes into the comment.
    """
    report = report if report is not None else ApplyReport()
    problems: list[str] = []
    ea = model.ea

    if not types.apply_decl(ea, f"unsigned char [{model.typed_size}]"):
        problems.append("array type")
    if not mlvalue.apply_block_header(ea, None):
        problems.append("header type")

    orig = mlvalue.block_name(ea)
    sym = parse_symbol(orig)
    if not orig:
        name = f"{NAME_PREFIX}{model.printable[:MAX_NAME_CHARS]}_{ea:X}"
        naming.safe_set_name(ea, name)
    elif orig.startswith(NAME_PREFIX):
        name = orig
    elif sym.kind is SymKind.STATIC_DATA:
        name = string_name(model, orig)
        if not naming.safe_set_name(ea, name, force=True):
            problems.append("rename")
    else:
        name = orig  # keep real OCaml / user symbols
    naming.set_header_name(ea, name)

    note = f"OCaml string, length {model.length}"
    if not model.well_padded:
        note += " (padding not zero)"
    ida_bytes.set_cmt(ea, note, True)

    if problems:
        report.add_failure(ea, "; ".join(problems))
    else:
        report.add_ok()
    return report


def identify_string(ea: int, report: ApplyReport | None = None) -> ApplyReport:
    """Analyze + apply the string at ``ea``; errors are recorded in the report (C8)."""
    report = report if report is not None else ApplyReport()
    try:
        model = analyze_string(IdaReader(), ea)
    except ValueError as exc:
        report.add_failure(ea, str(exc))
        return report
    if not model.well_padded:
        log.warn(f"string at {log.fmt_ea(ea)} is not well padded")
    return apply_string(model, report)
