"""Per-function runtime-block classification on the IDA side (WP4.2).

Analysis (``analyze_function``) reads the IDB only; the pure rules are in ``src.core.gcblocks``.
Results are persisted in the shared netnode store (contract C9) under the top-level key
``"gc_blocks"``::

    {"version": 1, "funcs": {"0x482b0": {"blocks": {"0x482e0": "exn_handler", ...},
                                          "plumbing": [[start, end, "alloc"], ...]}}}

Only non-MAIN blocks are stored (``MAIN`` is the default).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import ida_funcs
import ida_gdl
import ida_kernwin

from src.core import abi
from src.core.gcblocks import (
    Block,
    BlockKind,
    Plumbing,
    classify_blocks,
    plumbing_ranges,
)
from src.core.patterns import Match, find_all
from src.ida import insn as ida_insn
from src.ida import log
from src.modules.program import load_store, save_store
from src.modules.symbol import detect_idb_profile

STORE_KEY = "gc_blocks"
STORE_VERSION = 1


@dataclass(slots=True)
class FunctionBlocks:
    """Classification of one function. ``blocks`` maps block start -> kind (all blocks)."""

    func_ea: int
    blocks: dict[int, BlockKind]
    ranges: list[Block]
    plumbing: list[Plumbing]
    matches: list[Match] = field(default_factory=list)

    def count(self, kind: BlockKind) -> int:
        return sum(1 for k in self.blocks.values() if k is kind)


def ida_blocks(func: ida_funcs.func_t) -> list[Block]:
    """Basic blocks of ``func`` as the pure model (successors by start address)."""
    fc = ida_gdl.FlowChart(func)
    out: list[Block] = []
    for bb in fc:
        out.append(Block(bb.start_ea, bb.end_ea, tuple(s.start_ea for s in bb.succs())))
    return out


def ida_block_ids(func: ida_funcs.func_t) -> dict[int, int]:
    """``block start ea -> FlowChart id`` (the node number used by the graph view)."""
    return {bb.start_ea: bb.id for bb in ida_gdl.FlowChart(func)}


def analyze_function(func_ea: int, profile: abi.Profile | None = None) -> FunctionBlocks:
    """Classify the blocks of the function at ``func_ea`` (no IDB mutation)."""
    func = ida_funcs.get_func(func_ea)
    if func is None:
        raise ValueError(f"no function at 0x{func_ea:X}")
    insns, names = ida_insn.decode_with_names(func.start_ea)
    matches = find_all(insns, profile or detect_idb_profile(), names)
    ranges = ida_blocks(func)
    return FunctionBlocks(
        func.start_ea,
        classify_blocks(insns, matches, ranges),
        ranges,
        plumbing_ranges(matches),
        matches,
    )


# --------------------------------------------------------------------------- persistence


def _hx(ea: int) -> str:
    return f"0x{ea:X}"


def to_json(fb: FunctionBlocks) -> dict[str, Any]:
    return {
        "blocks": {_hx(s): k.value for s, k in fb.blocks.items() if k is not BlockKind.MAIN},
        "plumbing": [[p.start_ea, p.end_ea, p.kind.value] for p in fb.plumbing],
    }


def save_function(fb: FunctionBlocks) -> None:
    store = load_store()
    sec = store.get(STORE_KEY)
    if not isinstance(sec, dict) or sec.get("version") != STORE_VERSION:
        sec = {"version": STORE_VERSION, "funcs": {}}
    sec["funcs"][_hx(fb.func_ea)] = to_json(fb)
    save_store({**store, STORE_KEY: sec})


def load_function(func_ea: int) -> dict[str, Any] | None:
    """The stored record of a function (``None`` if absent or of another schema version)."""
    sec = load_store().get(STORE_KEY)
    if not isinstance(sec, dict) or sec.get("version") != STORE_VERSION:
        return None
    return sec.get("funcs", {}).get(_hx(func_ea))


def stored_kinds(func_ea: int) -> dict[int, BlockKind]:
    """Stored non-MAIN block kinds (``{}`` when never classified)."""
    rec = load_function(func_ea)
    if rec is None:
        return {}
    return {int(s, 16): BlockKind(k) for s, k in rec["blocks"].items()}


# --------------------------------------------------------------------------- action


def classify_current_function() -> None:
    """Action 'Classify runtime blocks (current function)': analyse, store and log a summary."""
    try:
        func = ida_funcs.get_func(ida_kernwin.get_screen_ea())
        if func is None:
            log.error("no function at the current address")
            return
        fb = analyze_function(func.start_ea)
        save_function(fb)
        parts = ", ".join(
            f"{k.value}={fb.count(k)}" for k in BlockKind if k is not BlockKind.MAIN and fb.count(k)
        )
        log.info(
            f"runtime blocks of {log.fmt_ea(func.start_ea)}: {len(fb.ranges)} blocks, "
            f"{fb.count(BlockKind.MAIN)} main" + (f", {parts}" if parts else "")
        )
    except Exception as exc:  # never raise into IDA (contract C4)
        log.error(f"classify runtime blocks failed: {exc!r}")
