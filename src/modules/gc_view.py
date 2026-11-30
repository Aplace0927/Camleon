"""Graph-view toggle for runtime blocks (WP4.3).

``Toggle runtime blocks (graph)`` tints every non-MAIN block of the current function (GC slow
path, stack-overflow tail, bound-error tail, exception handler) with the node colours of the IDA
graph view. It is fully reversible: before touching a node the previous ``node_info_t`` colours
are saved in the netnode store (top-level key ``"gc_view"``); the second toggle restores exactly
those values (or clears the colours if the node had none). Nothing in the listing changes and no
comments are written (use the "Annotate runtime patterns" action for that); grouping/collapsing
is deliberately not done because IDA groups are user data we could not restore reliably.
"""

from __future__ import annotations

from typing import Any

import ida_funcs
import ida_graph
import ida_kernwin

from src.core.gcblocks import BlockKind
from src.ida import log
from src.modules import gc_blocks
from src.modules.program import load_store, save_store

STORE_KEY = "gc_view"

# BGR (0xBBGGRR). Mid-light tints readable on both IDA themes.
COLORS: dict[BlockKind, int] = {
    BlockKind.GC_SLOWPATH: 0xA8D8FF,  # orange
    BlockKind.STACK_OVERFLOW: 0x9FE8FF,  # yellow
    BlockKind.BOUND_ERROR: 0xB0B0FF,  # red
    BlockKind.EXN_HANDLER: 0xFFD8A8,  # blue
}
_FLAGS = ida_graph.NIF_BG_COLOR


def _hx(ea: int) -> str:
    return f"0x{ea:X}"


def _read(gid: int, node: int) -> list[int] | None:
    """``[bg_color]`` currently stored for the node, ``None`` when it has no node info."""
    ni = ida_graph.node_info_t()
    if not ida_graph.get_node_info(ni, gid, node):
        return None
    return [ni.bg_color if ni.valid_bg_color() else -1]


def _write(gid: int, node: int, saved: list[int] | None) -> None:
    if saved is None or saved[0] == -1:
        ida_graph.clr_node_info(gid, node, _FLAGS)
        return
    ni = ida_graph.node_info_t()
    ni.bg_color = saved[0]
    ida_graph.set_node_info(gid, node, ni, _FLAGS)


def _section() -> dict[str, Any]:
    sec = load_store().get(STORE_KEY)
    return sec if isinstance(sec, dict) else {}


def _save_section(sec: dict[str, Any]) -> None:
    save_store({**load_store(), STORE_KEY: sec})


def is_applied(func_ea: int) -> bool:
    return _hx(func_ea) in _section()


def apply_function(func_ea: int) -> int:
    """Tint the runtime blocks of the function; returns the number of tinted nodes."""
    func = ida_funcs.get_func(func_ea)
    if func is None or is_applied(func.start_ea):
        return 0
    fb = gc_blocks.analyze_function(func.start_ea)
    gc_blocks.save_function(fb)
    ids = gc_blocks.ida_block_ids(func)
    gid = func.start_ea
    saved: dict[str, list[int] | None] = {}
    for start, kind in fb.blocks.items():
        color = COLORS.get(kind)
        node = ids.get(start)
        if color is None or node is None:
            continue
        saved[str(node)] = _read(gid, node)
        ni = ida_graph.node_info_t()
        ni.bg_color = color
        ida_graph.set_node_info(gid, node, ni, _FLAGS)
    sec = _section()
    sec[_hx(func.start_ea)] = saved
    _save_section(sec)
    return len(saved)


def restore_function(func_ea: int) -> int:
    """Undo :func:`apply_function`; returns the number of restored nodes."""
    sec = _section()
    saved = sec.pop(_hx(func_ea), None)
    if saved is None:
        return 0
    for node, prev in saved.items():
        _write(func_ea, int(node), prev)
    _save_section(sec)
    return len(saved)


def toggle_function(func_ea: int) -> bool:
    """Toggle the tint; returns ``True`` when the function is tinted afterwards."""
    if is_applied(func_ea):
        restore_function(func_ea)
        return False
    apply_function(func_ea)
    return True


def toggle_runtime_blocks_graph() -> None:
    """Action 'Toggle runtime blocks (graph)'."""
    try:
        func = ida_funcs.get_func(ida_kernwin.get_screen_ea())
        if func is None:
            log.error("no function at the current address")
            return
        on = toggle_function(func.start_ea)
        ida_kernwin.refresh_idaview_anyway()
        log.info(f"runtime blocks of {log.fmt_ea(func.start_ea)}: graph tint {'on' if on else 'off'}")
    except Exception as exc:  # never raise into IDA (contract C4)
        log.error(f"toggle runtime blocks failed: {exc!r}")
