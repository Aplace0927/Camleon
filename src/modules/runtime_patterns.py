"""Debug action: annotate OCaml runtime code patterns of the current function (WP4.1).

Analysis is pure (``src.core.patterns`` over ``src.ida.insn``); the only IDB mutation is a
comment per match, written through ``apply_comments``. User comments are never overwritten:
only comments that start with ``COMMENT_PREFIX`` are replaced, so re-running is idempotent.
"""

from __future__ import annotations

import ida_bytes
import ida_funcs
import ida_kernwin
import idautils

from src.core import abi
from src.core.patterns import Match, describe, find_all
from src.core.report import ApplyReport
from src.ida import insn as ida_insn
from src.ida import log

COMMENT_PREFIX = "[Camleon] "


def detect_idb_profile() -> abi.Profile:
    """Profile guessed from the IDB's symbol names (see ``abi.detect_profile`` for limits)."""
    return abi.detect_profile(n for _, n in idautils.Names())


def analyze_function(func_ea: int, profile: abi.Profile | None = None) -> list[Match]:
    """All runtime-pattern matches in the function at ``func_ea``. No IDB mutation."""
    insns, names = ida_insn.decode_with_names(func_ea)
    return find_all(insns, profile or detect_idb_profile(), names)


def apply_comments(matches: list[Match]) -> ApplyReport:
    """Set a non-repeatable comment at each match start (existing user comments are kept)."""
    report = ApplyReport()
    by_ea: dict[int, list[str]] = {}
    for m in matches:
        by_ea.setdefault(m.start_ea, []).append(describe(m))
    for ea, parts in sorted(by_ea.items()):
        old = ida_bytes.get_cmt(ea, False)
        if old and not old.startswith(COMMENT_PREFIX):
            report.add_skip("user comment present")
            continue
        text = COMMENT_PREFIX + "; ".join(parts)
        if old == text or ida_bytes.set_cmt(ea, text, False):
            report.add_ok()
        else:
            report.add_failure(ea, "set_cmt failed")
    return report


def annotate_runtime_patterns_current() -> None:
    try:
        func = ida_funcs.get_func(ida_kernwin.get_screen_ea())
        if func is None:
            log.error("no function at the current address")
            return
        matches = analyze_function(func.start_ea)
        report = apply_comments(matches)
        log.info(
            f"runtime patterns in {log.fmt_ea(func.start_ea)}: {len(matches)} matches, "
            + report.summary().splitlines()[0]
        )
    except Exception as exc:  # never raise into IDA (contract C4)
        log.error(f"annotate runtime patterns failed: {exc!r}")
