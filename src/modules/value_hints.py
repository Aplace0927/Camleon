"""User-selected interpretations of OCaml values in Hex-Rays pseudocode.

Hints are stored by function RVA. Locals use argument position or a register/stack
location together with definition address; ambiguous identities are ignored.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import ida_hexrays
import ida_idaapi
import ida_kernwin
import ida_loader
import ida_nalt

from src.core import abi
from src.ida import log
from src.modules import program

STORE_KEY = "value_hints"
_KINDS = frozenset(("tagged", "raw"))
_LITERAL_KINDS = frozenset(("Val_long", "Val_false", "Val_true", "Val_unit", "Val_none", "Val_emptylist"))
_cache: tuple[tuple[str, str], dict[str, Any]] | None = None


def _db_key() -> tuple[str, str]:
    digest = ida_nalt.retrieve_input_file_md5()
    return (ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "", digest.hex() if digest else "")


def clear_cache() -> None:
    """Forget the store snapshot, including when a database closes or reopens."""
    global _cache
    _cache = None


def _section() -> dict[str, Any]:
    global _cache
    key = _db_key()
    if _cache is None or _cache[0] != key:
        raw = program.load_store().get(STORE_KEY)
        _cache = (key, raw if isinstance(raw, dict) else {})
    return _cache[1]


def _function_key(cfunc: ida_hexrays.cfunc_t) -> str:
    return f"{cfunc.entry_ea - ida_nalt.get_imagebase():X}"


def _record(cfunc: ida_hexrays.cfunc_t) -> dict[str, Any]:
    raw = _section().get(_function_key(cfunc))
    return raw if isinstance(raw, dict) else {}


def _arg_position(cfunc: ida_hexrays.cfunc_t, idx: int) -> int | None:
    args = list(cfunc.argidx)
    return args.index(idx) if idx in args else None


def _local_identity(cfunc: ida_hexrays.cfunc_t, idx: int) -> str | None:
    lvars = cfunc.get_lvars()
    if not 0 <= idx < len(lvars):
        return None
    lv = lvars[idx]
    tif = lv.type()
    if lv.width != abi.WORD_SIZE or not tif.is_integral() or tif.is_floating() or tif.is_ptr():
        return None
    loc = lv.location
    if loc.is_reg1():
        place = f"r:{loc.reg1()}"
    elif lv.is_stk_var():
        place = f"s:{lv.get_stkoff()}"
    else:
        return None
    if lv.is_arg_var:
        pos = _arg_position(cfunc, idx)
        return f"a:{pos}:{place}" if pos is not None else None
    if lv.defea == ida_idaapi.BADADDR:
        return None
    return f"{place}:d:{lv.defea - cfunc.entry_ea}:w:{lv.width}"


def _identities(cfunc: ida_hexrays.cfunc_t) -> dict[int, str]:
    candidates = {i: key for i in range(len(cfunc.get_lvars())) if (key := _local_identity(cfunc, i)) is not None}
    counts = Counter(candidates.values())
    return {i: key for i, key in candidates.items() if counts[key] == 1}


def local_hints(cfunc: ida_hexrays.cfunc_t) -> dict[int, str]:
    """Current lvar index to user-selected tagged/raw kind, for unique stable identities."""
    raw = _record(cfunc).get("locals")
    if not isinstance(raw, dict):
        return {}
    return {i: kind for i, key in _identities(cfunc).items() if isinstance((kind := raw.get(key)), str) and kind in _KINDS}


def literal_hints(cfunc: ida_hexrays.cfunc_t) -> dict[str, str]:
    """Literal anchor to user-selected display kind for this function."""
    raw = _record(cfunc).get("literals")
    if not isinstance(raw, dict):
        return {}
    return {anchor: kind for anchor, kind in raw.items() if isinstance(anchor, str) and isinstance(kind, str) and kind in _LITERAL_KINDS}


def _save(cfunc: ida_hexrays.cfunc_t, section: dict[str, Any]) -> None:
    global _cache
    doc = program.load_store()
    merged = dict(doc.get(STORE_KEY, {})) if isinstance(doc.get(STORE_KEY), dict) else {}
    key = _function_key(cfunc)
    if section.get("locals") or section.get("literals"):
        merged[key] = section
    else:
        merged.pop(key, None)
    program.save_store({**doc, STORE_KEY: merged})
    _cache = (_db_key(), merged)
    from src.modules import hexrays_untag
    from src.ida import hexrays_views

    hexrays_untag.retry_function(cfunc.entry_ea)
    hexrays_views.refresh_all()


class _InterpretationChooser(ida_kernwin.Choose):
    """One selected OCaml interpretation (or cancellation)."""

    def __init__(self, options: list[str], title: str) -> None:
        super().__init__(title, [["Interpretation", 35]])
        self.options = options

    def OnGetSize(self) -> int:
        return len(self.options)

    def OnGetLine(self, n: int) -> list[str]:
        return [self.options[n]]


def _pick(options: list[str], title: str) -> str | None:
    selected = _InterpretationChooser(options, title).Show(True)
    return options[selected] if isinstance(selected, int) and 0 <= selected < len(options) else None


def _current_vdui() -> Any | None:
    widget = ida_kernwin.get_current_widget()
    if widget is None:
        return None
    vdui = ida_hexrays.get_widget_vdui(widget)
    return vdui if vdui is not None and vdui.cfunc is not None else None


def _selected() -> tuple[Any, ida_hexrays.cfunc_t] | None:
    vdui = _current_vdui()
    if vdui is None:
        return None
    vdui.get_current_item(ida_hexrays.USE_KEYBOARD)
    return vdui.item, vdui.cfunc


def _selected_expr(item: Any) -> Any | None:
    if item is None or not item.is_citem():
        return None
    citem = item.it
    if citem is None or not citem.is_expr():
        return None
    expr = getattr(item, "e", None)
    return expr if expr is not None and getattr(expr, "op", None) is not None else None


def _ensure_int_view() -> bool:
    from src.modules import hexrays_untag

    if hexrays_untag.is_installed():
        return True
    if not hexrays_untag.install():
        log.warn("could not enable OCaml int view")
        return False
    program.save_store({**program.load_store(), hexrays_untag.STORE_KEY: True})
    from src.ida import hexrays_views

    hexrays_views.refresh_all()
    log.info("OCaml int view enabled; reselect the value and choose its meaning")
    return False


def choose_interpretation() -> None:
    """Action: annotate the selected F5 local or literal with its OCaml meaning."""
    try:
        selection = _selected()
        if selection is None:
            log.info("select a local or literal in pseudocode first")
            return
        item, cfunc = selection
        expr = _selected_expr(item)
        if expr is None:
            log.info("select a local or literal in pseudocode first")
            return
        if not _ensure_int_view():
            return
        section = dict(_record(cfunc))
        if expr.op == ida_hexrays.cot_var:
            identities = _identities(cfunc)
            idx = expr.v.idx
            key = identities.get(idx)
            if key is None:
                log.warn("local identity is ambiguous or lacks a stable definition")
                return
            labels = {"Tagged OCaml integer": "tagged", "Raw integer": "raw"}
            options = [*labels, "Remove hint"]
            choice = _pick(options, "OCaml local interpretation")
            if choice is None:
                return
            hints = dict(section.get("locals", {}))
            if choice == "Remove hint":
                hints.pop(key, None)
            elif choice in labels:
                hints[key] = labels[choice]
            section["locals"] = hints
        else:
            from src.modules import hexrays_literal_hints
            selection = hexrays_literal_hints.literal_selection(cfunc, expr)
            if selection is None:
                log.warn("selected expression has no stable literal anchor; use Clear function hints")
                return
            anchor, choices = selection
            options = [*choices, "Remove hint"]
            choice = _pick(options, "OCaml literal interpretation")
            if choice is None:
                return
            hints = dict(section.get("literals", {}))
            if choice == "Remove hint":
                hints.pop(anchor, None)
            elif choice in choices:
                hints[anchor] = choice
            section["literals"] = hints
        _save(cfunc, section)
    except Exception as exc:  # noqa: BLE001 - action boundary
        log.error(f"value interpretation: {exc}")


def clear_function_hints() -> None:
    """Action: clear all manual hints in the current pseudocode function."""
    try:
        vdui = _current_vdui()
        if vdui is None:
            log.info("open the function in pseudocode first")
            return
        _save(vdui.cfunc, {})
    except Exception as exc:  # noqa: BLE001 - action boundary
        log.error(f"clear value interpretations: {exc}")
