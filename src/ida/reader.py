"""IDB-backed memory reader implementing ``src.core.memory.MemoryReader``.

Reads of unmapped addresses raise ``CamleonAnalysisError(ea, reason)`` from
``src.core.errors``. If that module is not importable (core not yet present),
a local ``ValueError`` subclass with the same constructor is used instead.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

import ida_bytes
import ida_ida
import ida_idaapi
import ida_name

if TYPE_CHECKING:
    from src.core.memory import MemoryReader  # noqa: F401

try:
    from src.core.errors import CamleonAnalysisError
except ImportError:  # pragma: no cover - fallback while core is absent
    class CamleonAnalysisError(ValueError):  # type: ignore[no-redef]
        def __init__(self, ea: int, reason: str) -> None:
            super().__init__(f"0x{ea:X}: {reason}")
            self.ea = ea
            self.reason = reason


class IdaReader:
    def __init__(self) -> None:
        self.word_size: int = 8 if ida_ida.inf_is_64bit() else 4

    def _check(self, ea: int, n: int = 1) -> None:
        if ea < 0 or not ida_bytes.is_mapped(ea):
            raise CamleonAnalysisError(ea, "unmapped address")
        if n > 1 and not ida_bytes.is_mapped(ea + n - 1):
            raise CamleonAnalysisError(ea + n - 1, "unmapped address")

    def word(self, ea: int) -> int:
        self._check(ea, self.word_size)
        if self.word_size == 8:
            return ida_bytes.get_qword(ea)
        return ida_bytes.get_dword(ea)

    def byte(self, ea: int) -> int:
        self._check(ea)
        return ida_bytes.get_byte(ea)

    def bytes(self, ea: int, n: int) -> bytes:
        if n <= 0:
            return b""
        self._check(ea, n)
        data = ida_bytes.get_bytes(ea, n)
        if data is None or len(data) != n:
            raise CamleonAnalysisError(ea, f"cannot read {n} bytes")
        return bytes(data)

    def name(self, ea: int) -> str:
        return ida_name.get_name(ea) or ""

    def name_ea(self, name: str) -> int | None:
        ea = ida_name.get_name_ea(ida_idaapi.BADADDR, name)
        return None if ea == ida_idaapi.BADADDR else ea


def _iter_names(start: int, end: int) -> Iterator[tuple[int, str]]:
    size = ida_name.get_nlist_size()
    idx = ida_name.get_nlist_idx(start)
    while idx < size:
        ea = ida_name.get_nlist_ea(idx)
        if ea >= end:
            break
        if ea >= start:
            yield ea, ida_name.get_nlist_name(idx)
        idx += 1


def iter_names(
    start: int, end: int, *, materialise: bool = False
) -> Iterable[tuple[int, str]]:
    """Named addresses in [start, end), in address order.

    Starts at the name-list index of ``start`` (no walk from the first name).

    The lazy generator reads IDA's *live* name list by index. Setting or deleting a name
    while iterating shifts indices (e.g. adding a ``HDR__x`` label before the cursor makes
    entries repeat or get skipped), so callers that rename while looping must pass
    ``materialise=True``, which returns a ``list`` snapshot taken up front.
    """
    gen = _iter_names(start, end)
    return list(gen) if materialise else gen


def iter_heads(start: int, end: int) -> Iterator[int]:
    ea = start if ida_bytes.is_head(ida_bytes.get_flags(start)) else ida_bytes.next_head(start, end)
    while ea != ida_idaapi.BADADDR and ea < end:
        yield ea
        ea = ida_bytes.next_head(ea, end)
