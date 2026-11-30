"""Errors raised by the pure core. Ref: docs/00-conventions.md contract C8."""

from __future__ import annotations


class CamleonAnalysisError(ValueError):
    """Malformed or unexpected runtime data at ``ea`` (``None`` if no address)."""

    def __init__(self, ea: int | None, reason: str) -> None:
        self.ea = ea
        self.reason = reason
        super().__init__(str(self))

    def __str__(self) -> str:
        if self.ea is None:
            return self.reason
        return f"0x{self.ea:X}: {self.reason}"


class NotAnObject(CamleonAnalysisError):
    """The bytes at ``ea`` look like a block header but cannot be an OCaml object (e.g. a custom
    block whose ``ops`` word is 0: string data). Callers count it as skipped, not failed."""
