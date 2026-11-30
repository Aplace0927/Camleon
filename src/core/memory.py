"""Memory access abstraction. Ref: docs/00-conventions.md contract C1."""

from __future__ import annotations

import struct
from typing import Protocol

from src.core.errors import CamleonAnalysisError


class MemoryReader(Protocol):
    """Read-only view of the analysed image (implemented over ida_bytes in src/ida)."""

    word_size: int

    def word(self, ea: int) -> int:
        """Unsigned little-endian word of ``word_size`` bytes."""
        ...

    def byte(self, ea: int) -> int: ...

    def bytes(self, ea: int, n: int) -> bytes: ...

    def name(self, ea: int) -> str:
        """Symbol name at ``ea`` or ``""``."""
        ...

    def name_ea(self, name: str) -> int | None: ...


def signed(value: int, bits: int) -> int:
    """Interpret the low ``bits`` bits of ``value`` as two's complement."""
    mask = (1 << bits) - 1
    value &= mask
    if value >> (bits - 1):
        value -= 1 << bits
    return value


class DictReader:
    """Test fake: a MemoryReader over ``{start_ea: raw_bytes}`` segments."""

    def __init__(
        self,
        segments: dict[int, bytes],
        names: dict[int, str] | None = None,
        word_size: int = 8,
    ) -> None:
        self.word_size = word_size
        self._segments = dict(segments)
        self._names = dict(names or {})

    @classmethod
    def from_words(
        cls,
        base: int,
        words: list[int],
        names: dict[int, str] | None = None,
    ) -> DictReader:
        """Pack 64-bit words little-endian at ``base`` (negatives as two's complement)."""
        raw = b"".join(struct.pack("<Q", w & 0xFFFFFFFFFFFFFFFF) for w in words)
        return cls({base: raw}, names)

    def bytes(self, ea: int, n: int) -> bytes:
        for start, raw in self._segments.items():
            if start <= ea and ea + n <= start + len(raw):
                return raw[ea - start : ea - start + n]
        raise CamleonAnalysisError(ea, f"unmapped read of {n} bytes")

    def byte(self, ea: int) -> int:
        return self.bytes(ea, 1)[0]

    def word(self, ea: int) -> int:
        return int.from_bytes(self.bytes(ea, self.word_size), "little")

    def name(self, ea: int) -> str:
        return self._names.get(ea, "")

    def name_ea(self, name: str) -> int | None:
        for ea, n in self._names.items():
            if n == name:
                return ea
        return None
