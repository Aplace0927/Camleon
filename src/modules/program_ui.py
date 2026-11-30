"""IDA presentation of the program model (WP3.4): function folders, unit chooser, class colours.

* ``organize_functions(model)`` moves functions into Functions-window folders by class and unit
  (``OCaml/<Unit>``, ``OCaml stdlib/<Unit>``, ``Helpers``, ``Runtime``, ``Other``) through
  ``ida_dirtree``. Idempotent. A function is moved only when it sits in the folder root or in a
  folder this module would itself create; functions the user filed in their own folders stay.
* ``UnitChooser`` / ``UserFunctionChooser``: ``ida_kernwin.Choose`` views (unit table with sizes
  and function counts; list of user-code functions = the "show only user code" view).
* ``toggle_class_colors``: function background colour per class (default off, state in the
  netnode store under ``"program_ui"``). Only functions without a colour are tinted, and only
  our own colours are removed again, so user colours and gc_view's graph-node tints (which
  are node-level and take precedence in graph view) are never touched.

IDA 9 limits: ``ida_dirtree`` has no API to hide or collapse folders and the Functions window
filter (Ctrl+F) cannot be set from Python, hence the dedicated "user functions" chooser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import ida_dirtree
import ida_funcs
import ida_kernwin
import idautils
import idc

from src.core.errors import CamleonAnalysisError
from src.core.program import FuncClass, ProgramModel
from src.core.program_view import (
    CLASS_COLORS,
    COLUMNS,
    count_by_unit,
    folder_for,
    jump_target,
    managed_folders,
    row_cells,
    unit_rows,
)
from src.ida import log
from src.modules.program import get_program_model, load_store, save_store, with_text_range

STORE_KEY = "program_ui"
_DEFCOLOR = 0xFFFFFFFF  # idc.DEFCOLOR: "no colour"


def ui_model() -> ProgramModel:
    """The stored program model with ``text_range`` filled in (needed by the classification)."""
    return with_text_range(get_program_model())


def all_functions() -> list[tuple[int, str]]:
    return [(ea, ida_funcs.get_func_name(ea) or "") for ea in idautils.Functions()]


# --------------------------------------------------------------------------- folders


@dataclass(slots=True)
class FolderReport:
    moved: int = 0
    unchanged: int = 0
    kept_user_folder: int = 0
    failed: int = 0
    folders_created: int = 0
    failures: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"moved={self.moved} unchanged={self.unchanged} kept_in_user_folder="
            f"{self.kept_user_folder} failed={self.failed} folders_created={self.folders_created}"
        )


class _Snapshot(ida_dirtree.dirtree_visitor_t):
    """One traversal: function inode (= start ea) -> absolute path, plus the set of folders."""

    def __init__(self, dt: ida_dirtree.dirtree_t) -> None:
        super().__init__()
        self.dt = dt
        self.funcs: dict[int, str] = {}
        self.dirs: set[str] = set()

    def visit(self, cursor: Any, de: Any) -> int:
        path = str(self.dt.get_abspath(cursor))
        if de.isdir:
            self.dirs.add(path.strip("/"))
        else:
            self.funcs[de.idx] = path
        return 0


def _snapshot(dt: ida_dirtree.dirtree_t) -> _Snapshot:
    snap = _Snapshot(dt)
    dt.traverse(snap)
    return snap


def function_folder(path: str) -> str:
    """Folder of an absolute entry path (``/OCaml/S02/f`` -> ``OCaml/S02``; root -> ``""``)."""
    return path.rsplit("/", 1)[0].strip("/")


def organize_functions(model: ProgramModel | None = None) -> FolderReport:
    """Move every function into its class/unit folder; see the module docstring for the rules."""
    model = with_text_range(model) if model is not None else ui_model()
    dt = ida_dirtree.get_std_dirtree(ida_dirtree.DIRTREE_FUNCS)
    snap = _snapshot(dt)
    ours = managed_folders(model)
    rep = FolderReport()
    for ea, name in all_functions():
        cur = snap.funcs.get(ea)
        if cur is None:
            continue  # not in the tree (should not happen)
        target = folder_for(model.class_of(ea, name), model.code_unit_of(ea))
        cur_dir = function_folder(cur)
        if cur_dir == target:
            rep.unchanged += 1
            continue
        if cur_dir and cur_dir not in ours:
            rep.kept_user_folder += 1  # the user filed it somewhere else: leave it
            continue
        parts = target.split("/")
        for i in range(1, len(parts) + 1):
            sub = "/".join(parts[:i])
            if sub not in snap.dirs:
                if dt.mkdir(sub) != ida_dirtree.DTE_OK:
                    break
                snap.dirs.add(sub)
                rep.folders_created += 1
        leaf = cur.rsplit("/", 1)[1]
        err = dt.rename(cur, f"/{target}/{leaf}")
        if err == ida_dirtree.DTE_OK:
            rep.moved += 1
        else:
            rep.failed += 1
            if len(rep.failures) < 10:
                rep.failures.append(f"{log.fmt_ea(ea)} {name}: {dt.errstr(err)}")
    return rep


def organize_functions_safe(model: ProgramModel | None = None) -> FolderReport | None:
    """:func:`organize_functions` that logs instead of raising (used from other actions)."""
    try:
        rep = organize_functions(model)
    except Exception as exc:  # noqa: BLE001 - never raise into IDA (contract C4)
        log.error(f"organize functions failed: {exc!r}")
        return None
    log.info(f"function folders: {rep.summary()}")
    for f in rep.failures:
        log.warn(f)
    return rep


def organize_functions_action() -> None:
    """Action: group the Functions window into unit folders."""
    try:
        ui_model()
    except CamleonAnalysisError as exc:
        log.error(f"program model: {exc}")
        return
    organize_functions_safe()


# --------------------------------------------------------------------------- choosers


def _jump(ea: int | None, what: str) -> None:
    if ea is None:
        log.warn(f"unit has no {what} address")
        return
    ida_kernwin.jumpto(ea)


class UnitChooser(ida_kernwin.Choose):
    """Table of compilation units; Enter/double-click jumps to the unit's entry."""

    def __init__(self, model: ProgramModel, user_only: bool = False) -> None:
        widths = (4, 28, 8, 10, 10, 10)
        super().__init__(
            "Camleon: OCaml units" + (" (user)" if user_only else ""),
            [[c, w] for c, w in zip(COLUMNS, widths, strict=True)],
            flags=ida_kernwin.Choose.CH_RESTORE | ida_kernwin.Choose.CH_CAN_REFRESH,
        )
        self.model = model
        self.rows = unit_rows(model, count_by_unit(model, all_functions()), user_only)
        self.items = [row_cells(r) for r in self.rows]
        self._cmds = {
            self.AddCommand(f"Jump to {what}", ida_kernwin.CHOOSER_POPUP_MENU): key
            for what, key in (
                ("module block", "module"),
                ("code begin", "code"),
                ("data begin", "data"),
            )
        }

    def OnGetSize(self) -> int:
        return len(self.items)

    def OnGetLine(self, n: int) -> list[str]:
        return self.items[n]

    def OnSelectLine(self, n: int) -> tuple[int]:
        _jump(jump_target(self.rows[n].unit, "entry"), "entry")
        return (ida_kernwin.Choose.NOTHING_CHANGED,)

    def OnCommand(self, n: int, cmd_id: int) -> int:
        key = self._cmds.get(cmd_id)
        if key is not None and 0 <= n < len(self.rows):
            _jump(jump_target(self.rows[n].unit, key), key)
        return ida_kernwin.Choose.NOTHING_CHANGED


class UserFunctionChooser(ida_kernwin.Choose):
    """Only the functions classified ``ocaml_user`` ("show only user code")."""

    def __init__(self, model: ProgramModel) -> None:
        super().__init__(
            "Camleon: OCaml user functions",
            [["Address", 16], ["Name", 40], ["Unit", 24], ["Size", 8]],
            flags=ida_kernwin.Choose.CH_RESTORE,
        )
        self.items: list[list[str]] = []
        self.eas: list[int] = []
        for ea, name in all_functions():
            if model.class_of(ea, name) is not FuncClass.OCAML_USER:
                continue
            f = ida_funcs.get_func(ea)
            unit = model.code_unit_of(ea)
            self.eas.append(ea)
            self.items.append(
                [log.fmt_ea(ea), name, unit.name if unit else "", f"0x{f.size():X}" if f else ""]
            )

    def OnGetSize(self) -> int:
        return len(self.items)

    def OnGetLine(self, n: int) -> list[str]:
        return self.items[n]

    def OnSelectLine(self, n: int) -> tuple[int]:
        ida_kernwin.jumpto(self.eas[n])
        return (ida_kernwin.Choose.NOTHING_CHANGED,)


def show_units() -> None:
    """Action: chooser of all compilation units."""
    UnitChooser(ui_model()).Show()


def show_user_units() -> None:
    """Action: chooser of the user (non-stdlib) units only."""
    UnitChooser(ui_model(), user_only=True).Show()


def show_user_functions() -> None:
    """Action: chooser of the functions of user units only."""
    UserFunctionChooser(ui_model()).Show()


# --------------------------------------------------------------------------- colours


def _section() -> dict[str, Any]:
    sec = load_store().get(STORE_KEY)
    return sec if isinstance(sec, dict) else {}


def _save_section(sec: dict[str, Any]) -> None:
    save_store({**load_store(), STORE_KEY: sec})


def colors_enabled() -> bool:
    return bool(_section().get("colors_on"))


def apply_class_colors(model: ProgramModel) -> int:
    """Tint functions that have no colour yet; remember each tinted ea. Returns how many."""
    sec = _section()
    ours: dict[str, int] = dict(sec.get("colors", {}))
    n = 0
    for ea, name in all_functions():
        color = CLASS_COLORS[model.class_of(ea, name)]
        if str(ea) in ours or idc.get_color(ea, idc.CIC_FUNC) != _DEFCOLOR:
            continue  # already tinted by us / the user chose a colour
        if idc.set_color(ea, idc.CIC_FUNC, color):
            ours[str(ea)] = color
            n += 1
    sec["colors"] = ours
    sec["colors_on"] = True
    _save_section(sec)
    return n


def remove_class_colors() -> int:
    """Clear exactly the colours we set (a function the user recoloured since keeps its colour)."""
    sec = _section()
    ours: dict[str, int] = sec.pop("colors", {})
    sec.pop("colors_on", None)
    n = 0
    for key, color in ours.items():
        ea = int(key)
        if idc.get_color(ea, idc.CIC_FUNC) == color:
            idc.set_color(ea, idc.CIC_FUNC, _DEFCOLOR)
            n += 1
    _save_section(sec)
    return n


def toggle_class_colors() -> None:
    """Action: toggle the per-class function colours (default off)."""
    try:
        if colors_enabled():
            n = remove_class_colors()
            log.info(f"class colours off ({n} functions restored)")
        else:
            n = apply_class_colors(ui_model())
            log.info(f"class colours on ({n} functions tinted)")
        ida_kernwin.refresh_idaview_anyway()
    except Exception as exc:  # noqa: BLE001 - never raise into IDA (contract C4)
        log.error(f"toggle class colours failed: {exc!r}")
