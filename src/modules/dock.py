"""The Camleon dock (U1): status header, one checkbox per Hex-Rays view, one-click buttons.

A dockable ``ida_kernwin.PluginForm``. Opened by the top-level action ``Camleon panel``
(:func:`show_dock`), remembered in the IDB (store key ``dock``: ``open``, ``last_identify``) and
re-opened at database open (:func:`restore`).

The view checkboxes come from the registry in :mod:`src.modules.views`, so a new view shows up
here without touching this file. Without Hex-Rays they are disabled with a note. Nothing here
may raise into IDA (contract C4): every slot is wrapped, and the Qt binding (PyQt5 in IDA 9.0,
PySide6 in later releases) is imported lazily.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import ida_kernwin
import ida_name

from src.core.report import ApplyReport
from src.ida import log
from src.modules import program, views

STORE_KEY = "dock"
FORM_TITLE = "Camleon"
_POLL_MS = 1500

_form: "CamleonDock | None" = None
_closing_since = 0.0  # time of the last File > Close/Quit request: the dock then stays "open"
_CLOSING_WINDOW_S = 15.0
_CLOSE_ACTIONS = frozenset({"CloseBase", "Quit", "QuitIDA", "QuitWithoutSaving"})


# --------------------------------------------------------------------------- persistence


def _section() -> dict[str, Any]:
    sec = program.load_store().get(STORE_KEY)
    return dict(sec) if isinstance(sec, dict) else {}


def _save_section(**changes: Any) -> None:
    try:
        sec = {**_section(), **changes}
        program.save_store({**program.load_store(), STORE_KEY: sec})
    except Exception as exc:  # noqa: BLE001 - the database may be closing
        log.debug(f"dock: cannot save state: {exc!r}")


def record_identify(report: ApplyReport | None, include_stdlib: bool) -> None:
    """Remember the outcome of the last Identify All run (shown in the dock header)."""
    if report is None:
        return
    _save_section(
        last_identify={
            "time": int(time.time()),
            "stdlib": bool(include_stdlib),
            "ok": report.ok,
            "skipped": report.skipped,
            "failed": report.failed,
        }
    )
    if _form is not None:
        _form.refresh_header()


def last_identify() -> dict[str, Any] | None:
    rec = _section().get("last_identify")
    return rec if isinstance(rec, dict) else None


def was_open() -> bool:
    return bool(_section().get("open"))


# --------------------------------------------------------------------------- status


def gather_status() -> dict[str, str]:
    """Header texts. Reads only (names, the stored program model); never modifies the IDB."""
    from src.modules.symbol import detect_idb_profile

    out: dict[str, str] = {}
    n_caml = sum(
        1
        for i in range(ida_name.get_nlist_size())
        if (ida_name.get_nlist_name(i) or "").startswith("caml")
    )
    if n_caml == 0:
        out["profile"] = views.format_profile(None, False, False)
        out["build"] = "-"
        out["units"] = "-"
        return out
    profile = detect_idb_profile()
    out["profile"] = views.format_profile(profile.name, profile.supported, True)
    out["build"] = "flambda" if profile.flambda else "no flambda"
    model = None
    try:
        model = program.load_model()
    except Exception as exc:  # noqa: BLE001
        log.debug(f"dock: stored model unreadable: {exc!r}")
    if model is None:
        out["units"] = "unknown (run Identify All Units)"
        return out
    user = sum(1 for u in model.units if not u.is_stdlib)
    out["units"] = f"{len(model.units)} total: {user} user, {len(model.units) - user} stdlib/startup"
    anchored = [u for u in model.units if u.module_block is not None]
    if anchored:
        stripped = not any((ida_name.get_name(u.module_block) or "").startswith("caml") for u in anchored)
        out["build"] += ", stripped" if stripped else ", symbols present"
    return out


def _hexrays_available() -> bool:
    try:
        import ida_hexrays

        return bool(ida_hexrays.init_hexrays_plugin())
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- Qt


def _qt():
    """``(QtWidgets, QtCore)`` of whichever binding this IDA ships."""
    try:
        from PyQt5 import QtCore, QtWidgets

        return QtWidgets, QtCore
    except ImportError:
        from PySide6 import QtCore, QtWidgets

        return QtWidgets, QtCore


def _guarded(fn: Callable[[], Any]) -> Callable[..., None]:
    """Qt slot wrapper: swallow and log (contract C4); accepts the signal's arguments."""

    def slot(*_args: Any) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            log.error(f"dock: {type(exc).__name__}: {exc}")

    return slot


class CamleonDock(ida_kernwin.PluginForm):
    def __init__(self) -> None:
        super().__init__()
        self._boxes: dict[str, Any] = {}
        self._labels: dict[str, Any] = {}
        self._timer = None
        self._has_hexrays = False

    # -- PluginForm callbacks -------------------------------------------------------------

    def OnCreate(self, form) -> None:  # noqa: N802
        try:
            self._build(self.FormToPyQtWidget(form))
        except Exception as exc:  # noqa: BLE001
            log.error(f"dock: cannot build the panel: {type(exc).__name__}: {exc}")

    def OnClose(self, form) -> None:  # noqa: N802
        global _form
        try:
            if self._timer is not None:
                self._timer.stop()
                self._timer = None
            if time.time() - _closing_since > _CLOSING_WINDOW_S:
                _save_section(open=False)
        except Exception:  # noqa: BLE001
            pass
        _form = None

    # -- UI -------------------------------------------------------------------------------

    def _build(self, parent) -> None:
        qw, qc = _qt()
        self._has_hexrays = _hexrays_available()
        root = qw.QVBoxLayout(parent)

        head = qw.QGroupBox("Binary")
        form = qw.QFormLayout(head)
        # macOS defaults to FieldsStayAtSizeHint: a word-wrapped value label is then sized to its
        # short hint, wraps, and its second line is clipped ("no flambda," / "1 user, 22").
        policy = getattr(qw.QFormLayout, "FieldGrowthPolicy", qw.QFormLayout)
        form.setFieldGrowthPolicy(policy.AllNonFixedFieldsGrow)
        for key, title in (("profile", "OCaml"), ("build", "Build"), ("units", "Units"),
                           ("identify", "Last Identify All")):
            lab = qw.QLabel("...")
            lab.setTextInteractionFlags(qc.Qt.TextSelectableByMouse)
            lab.setWordWrap(True)
            form.addRow(title + ":", lab)
            self._labels[key] = lab
        root.addWidget(head)

        box = qw.QGroupBox("Decompiler views")
        v = qw.QVBoxLayout(box)
        if not self._has_hexrays:
            note = qw.QLabel("Hex-Rays decompiler not available: views are disabled.")
            note.setWordWrap(True)
            v.addWidget(note)
        for view in views.available_views():
            cb = qw.QCheckBox(view.label)
            cb.setToolTip(view.tooltip)
            cb.setEnabled(self._has_hexrays)
            cb.toggled.connect(_guarded(lambda view=view, cb=cb: self._on_toggle(view, cb)))
            v.addWidget(cb)
            self._boxes[view.key] = cb
        row = qw.QHBoxLayout()
        for text, tip, fn in (
            ("Readable preset", "Clean decompilation + int + closure + r14/r15 + type propagation",
             views.readable_preset),
            ("Plain", "Every Camleon view off (plain Hex-Rays output)", views.plain_preset),
        ):
            row.addWidget(self._button(text, tip, fn, needs_hexrays=True))
        v.addLayout(row)
        root.addWidget(box)

        actions = qw.QGroupBox("Actions")
        grid = qw.QGridLayout(actions)
        for i, (text, tip, fn) in enumerate(self._actions()):
            grid.addWidget(self._button(text, tip, fn), i // 2, i % 2)
        root.addWidget(actions)
        root.addStretch(1)

        self.refresh_header()
        self.refresh_views()
        self._timer = qc.QTimer(parent)
        self._timer.timeout.connect(_guarded(self.refresh_views))
        self._timer.start(_POLL_MS)

    @staticmethod
    def _actions() -> list[tuple[str, str, Callable[[], Any]]]:
        from src.modules import frametable, init_view, program_ui

        return [
            ("Identify All Units", "Identify closures/strings of every user unit and apply all passes",
             program.identify_all_units),
            ("Show Units", "List the compilation units", program_ui.show_units),
            ("Unit Initialisation", "One row per unit in caml_program order", init_view.show_init_view),
            ("Organize folders", "Group the Functions window into unit folders",
             program_ui.organize_functions_action),
            ("Annotate frametables", "Comment call sites with frame size, live roots, source line",
             frametable.annotate_frametables_all),
        ]

    def _button(self, text: str, tip: str, fn: Callable[[], Any], needs_hexrays: bool = False):
        qw, _ = _qt()
        btn = qw.QPushButton(text)
        btn.setToolTip(tip)
        if needs_hexrays and not self._has_hexrays:
            btn.setEnabled(False)

        def run() -> None:
            fn()
            self.refresh_header()
            self.refresh_views()

        btn.clicked.connect(_guarded(run))
        return btn

    # -- refresh --------------------------------------------------------------------------

    def refresh_header(self) -> None:
        try:
            status = gather_status()
        except Exception as exc:  # noqa: BLE001
            log.debug(f"dock: status failed: {exc!r}")
            status = {"profile": "unknown", "build": "-", "units": "-"}
        status["identify"] = views.format_identify(last_identify())
        for key, lab in self._labels.items():
            lab.setText(status.get(key, "-"))

    def refresh_views(self) -> None:
        """Sync every checkbox with the live state (called by the poll timer and after actions)."""
        live = views.states()
        for key, cb in self._boxes.items():
            want = live.get(key, False)
            if cb.isChecked() != want:
                cb.blockSignals(True)
                cb.setChecked(want)
                cb.blockSignals(False)

    def _on_toggle(self, view: views.View, cb) -> None:
        on = cb.isChecked()
        if not views.set_view(view, on):
            log.error(f"dock: cannot switch '{view.label}' {'on' if on else 'off'}")
        from src.ida import hexrays_views

        hexrays_views.refresh_all()
        self.refresh_views()


# --------------------------------------------------------------------------- public API


def show_dock() -> None:
    """Action 'Camleon panel': open (or focus) the dock."""
    global _form
    try:
        if _form is not None:
            widget = ida_kernwin.find_widget(FORM_TITLE)
            if widget is not None:
                ida_kernwin.activate_widget(widget, True)
                return
        _form = CamleonDock()
        _form.Show(
            FORM_TITLE,
            options=ida_kernwin.PluginForm.WOPN_PERSIST | ida_kernwin.PluginForm.WOPN_DP_RIGHT,
        )
        _save_section(open=True)
    except Exception as exc:  # noqa: BLE001
        _form = None
        log.error(f"dock: cannot open the panel: {type(exc).__name__}: {exc}")


class _ClosingHooks(ida_kernwin.UI_Hooks):
    """Notes File > Close/Quit, so the dock closing with the database stays remembered as open."""

    def preprocess_action(self, name: str) -> int:
        global _closing_since
        if name in _CLOSE_ACTIONS:
            _closing_since = time.time()
        return 0

    def database_closed(self) -> None:
        global _hooks
        self.unhook()
        _hooks = None  # re-hooked by restore() for the next database


_hooks: _ClosingHooks | None = None


def restore() -> None:
    """At database open: re-open the dock if it was open (GUI only). Never raises."""
    global _hooks
    try:
        if _hooks is None:
            _hooks = _ClosingHooks()
            _hooks.hook()
        if not ida_kernwin.is_idaq() or not was_open():
            return

        def later() -> int:
            show_dock()
            return -1  # one shot

        ida_kernwin.register_timer(400, later)  # after the main window is up
    except Exception as exc:  # noqa: BLE001
        log.debug(f"dock: restore failed: {exc!r}")
