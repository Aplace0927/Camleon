"""Aggregated result of an apply/scan run. Ref: docs/00-conventions.md contract C8."""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_FAILURES = 20


@dataclass
class ApplyReport:
    ok: int = 0
    skipped: int = 0
    failed: int = 0
    failures: list[tuple[int | None, str]] = field(default_factory=list)
    skip_reasons: dict[str, int] = field(default_factory=dict)

    def add_ok(self) -> None:
        self.ok += 1

    def add_skip(self, reason: str = "") -> None:
        self.skipped += 1
        if reason:
            self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1

    def add_failure(self, ea: int | None, reason: str) -> None:
        self.failed += 1
        if len(self.failures) < MAX_FAILURES:
            self.failures.append((ea, reason))

    def merge(self, other: ApplyReport) -> None:
        self.ok += other.ok
        self.skipped += other.skipped
        self.failed += other.failed
        room = MAX_FAILURES - len(self.failures)
        if room > 0:
            self.failures.extend(other.failures[:room])
        for reason, n in other.skip_reasons.items():
            self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + n

    def summary(self) -> str:
        lines = [f"ok={self.ok} skipped={self.skipped} failed={self.failed}"]
        for ea, reason in self.failures:
            where = f"0x{ea:X}" if ea is not None else "?"
            lines.append(f"  {where}: {reason}")
        if self.failed > len(self.failures):
            lines.append(f"  ... and {self.failed - len(self.failures)} more")
        return "\n".join(lines)
