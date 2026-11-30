"""Refresh every open Hex-Rays pseudocode window after a view toggle.

The toggles (clean decompilation, OCaml int view, closure call view, register typing) change
what the decompiler produces; Hex-Rays only re-decompiles a function when its cached result is
dirty and its window is refreshed. Refreshing only the focused widget left the other
pseudocode windows stale (GUI test #3), so every ``Pseudocode-<letter>`` window is refreshed.
No-op without a GUI (idalib) or without Hex-Rays.
"""

from __future__ import annotations

import string

import ida_kernwin

from src.ida import log

try:  # Hex-Rays is optional
    import ida_hexrays
except ImportError:  # pragma: no cover
    ida_hexrays = None  # type: ignore[assignment]


def open_pseudocode_views() -> list:
    """``vdui_t`` of every open pseudocode window (``Pseudocode-A`` ... ``Pseudocode-Z``)."""
    if ida_hexrays is None:
        return []
    out = []
    for letter in string.ascii_uppercase:
        widget = ida_kernwin.find_widget(f"Pseudocode-{letter}")
        if widget is None:
            continue
        vdui = ida_hexrays.get_widget_vdui(widget)
        if vdui is not None:
            out.append(vdui)
    return out


def refresh_all() -> int:
    """Drop cached decompilations and re-decompile every open pseudocode window.

    Returns the number of windows refreshed. Never raises (best effort, contract C4).
    """
    if ida_hexrays is None:
        return 0
    n = 0
    try:
        ida_hexrays.clear_cached_cfuncs()
        for vdui in open_pseudocode_views():
            try:
                if vdui.cfunc is not None:
                    ida_hexrays.mark_cfunc_dirty(vdui.cfunc.entry_ea)
                vdui.refresh_view(True)
                n += 1
            except Exception as exc:  # noqa: BLE001 - one window must not stop the others
                log.debug(f"refresh of a pseudocode window failed: {exc!r}")
        ida_kernwin.refresh_idaview_anyway()
    except Exception as exc:  # noqa: BLE001
        log.debug(f"refreshing pseudocode windows failed: {exc!r}")
    return n
