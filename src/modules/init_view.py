"""Initialisation view (WP3.5): what each unit's ``camlFoo.entry`` loads and executes.

Analysis (no IDB mutation): :func:`analyze_unit_init` combines the WP1.5 module fields
(:func:`src.modules.modblock.module_fields`) with the entry simulation trace
(store site per field, calls) into a pure :class:`~src.core.init_view.UnitInit`.
Application: a repeatable function comment on ``.entry`` and an anterior comment at each
field store site (both carry the ``[Camleon init]`` marker; text without it is never touched),
plus the netnode store (key ``"init_view"``). Browsing: the "Unit initialisation" chooser
(one row per unit in ``caml_program`` order) with popups for the fields / calls of a unit.

The Functions-window sub-folder ``OCaml/<Unit>/init`` (WP3.4) is not done: ``program_ui`` has no
public hook for per-function folder overrides and ``organize_functions`` would move the entry
back on its next run.
"""

from __future__ import annotations

import ida_funcs
import ida_kernwin
import ida_lines

from src.core import abi, init_view
from src.core.errors import CamleonAnalysisError
from src.core.init_view import UnitInit
from src.core.modblock import EntryTrace, ModuleField, module_block_size, simulate_entry
from src.core.program import ProgramModel, Unit
from src.core.report import ApplyReport
from src.ida import log
from src.ida.insn import decode_with_names
from src.ida.reader import IdaReader
from src.modules import modblock
from src.modules.program import get_program_model, load_store, save_store
from src.modules.symbol import detect_idb_profile, prepare_profile

STORE_KEY = "init_view"
STORE_VERSION = 1
_E_PREV = ida_lines.E_PREV  # anterior comment line 0 is E_PREV + 0


# --------------------------------------------------------------------------- store


def _load_doc() -> dict:
    doc = load_store().get(STORE_KEY)
    if not isinstance(doc, dict) or doc.get("version") != STORE_VERSION:
        return {"version": STORE_VERSION, "units": {}, "sites": {}}
    doc.setdefault("units", {})
    doc.setdefault("sites", {})
    return doc


def _save_doc(doc: dict) -> None:
    save_store({**load_store(), STORE_KEY: doc})


def total_units() -> int | None:
    """Number of units called by ``caml_program`` when the view was built."""
    return _load_doc().get("total")


def unit_inits() -> list[UnitInit]:
    """Stored initialisation summaries in link order (``[]`` if never built)."""
    doc = _load_doc()
    out = []
    for d in doc["units"].values():
        try:
            out.append(UnitInit.from_json(d))
        except (KeyError, TypeError, ValueError):
            continue
    return init_view.sorted_units(out)


def unit_init(unit_name: str) -> UnitInit | None:
    """Stored initialisation summary of one unit, or ``None``."""
    d = _load_doc()["units"].get(unit_name)
    if d is None:
        return None
    try:
        return UnitInit.from_json(d)
    except (KeyError, TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- analysis


def analyze_unit_init(unit: Unit, profile: abi.Profile) -> UnitInit | None:
    """Build the :class:`UnitInit` of ``unit`` (``None`` without entry/module block)."""
    if unit.entry is None or unit.is_startup:
        return None
    reader = IdaReader()
    fields: list[ModuleField] = modblock.module_fields(unit.name)
    block = modblock.module_block_ea(unit.name)
    if not fields or block is None:
        res = modblock.analyze_unit(unit, profile)
        if res is None:
            return None
        block, fields = res
    insns, names = decode_with_names(unit.entry)
    trace = EntryTrace()
    simulate_entry(insns, block, module_block_size(reader, block), reader, names, trace)
    return init_view.build_unit_init(
        unit.name, unit.entry, unit.order, fields, trace, reader, names,
        module_ea=block, prefer_sep=profile.symbol_sep,
        overrides=_module_overrides(unit.name),
    )  # fmt: skip


def _module_overrides(unit_name: str) -> dict[int, tuple[str, str]]:
    """Phase 2 / S4: the fields that are sub-modules / functor applications, from the WP1.5 store."""
    out: dict[int, tuple[str, str]] = {}
    try:
        subs, apps = modblock.unit_modules(unit_name)
    except Exception as exc:  # noqa: BLE001 - optional, never blocks the init view
        log.debug(f"init view: sub-module records of {unit_name}: {exc!r}")
        return out
    for tname, rec in subs.items():
        slot = rec.get("slot")
        if slot is not None:
            out[slot] = (init_view.F_SUBMODULE, init_view.submodule_desc(tname, rec["names"]))
    for a in apps:
        out[a["slot"]] = (
            init_view.F_FUNCTOR_APP,
            init_view.functor_app_desc(a["display"], [lab for lab, _n in a["args"]]),
        )
    return out


# --------------------------------------------------------------------------- application


def _entry_name(ea: int) -> str:
    return ida_funcs.get_func_name(ea) or ""


def _set_function_comment(ui: UnitInit, text: str, report: ApplyReport) -> bool:
    func = ida_funcs.get_func(ui.entry_ea)
    if func is None:
        report.add_skip("entry is not a function")
        return False
    cur = ida_funcs.get_func_cmt(func, True)
    if cur and not init_view.is_ours(cur):
        report.add_skip("entry has a user function comment")
        log.info(f"{ui.unit}: user comment on {log.fmt_ea(ui.entry_ea)} kept")
        return False
    if cur == text:
        report.add_skip("function comment unchanged")
        return True
    if not ida_funcs.set_func_cmt(func, text, True):
        report.add_failure(ui.entry_ea, f"set function comment of {ui.unit}")
        return False
    report.add_ok()
    return True


def _set_site_comment(ea: int, text: str, report: ApplyReport) -> bool:
    cur = ida_lines.get_extra_cmt(ea, _E_PREV)
    if cur and not init_view.is_ours(cur):
        report.add_skip("store site has a user comment")
        return False
    if cur == text:
        report.add_skip("site comment unchanged")
        return True
    ida_lines.update_extra_cmt(ea, _E_PREV, text)
    report.add_ok()
    return True


def _clear_stale_sites(old: list[int], keep: set[int]) -> None:
    """Remove our anterior comments at sites that are no longer store sites."""
    for ea in old:
        if ea in keep:
            continue
        cur = ida_lines.get_extra_cmt(ea, _E_PREV)
        if cur and init_view.is_ours(cur):
            ida_lines.del_extra_cmt(ea, _E_PREV)


def apply_unit_init(
    ui: UnitInit, total_units: int | None, profile: abi.Profile, report: ApplyReport | None = None
) -> list[int]:
    """Write the comments for one unit; returns the store-site addresses commented."""
    report = report if report is not None else ApplyReport()
    text = init_view.function_comment(ui, total_units, profile.symbol_sep)
    _set_function_comment(ui, text, report)
    sites: list[int] = []
    for f in ui.fields:
        if f.store_ea is None:
            continue
        if _set_site_comment(f.store_ea, init_view.site_comment(f), report):
            sites.append(f.store_ea)
    return sites


def build_all(
    model: ProgramModel, profile: abi.Profile | None = None, include_stdlib: bool = False
) -> ApplyReport:
    """Analyse + apply the initialisation view of every selected unit; one stored document."""
    profile = profile or detect_idb_profile()
    abi.require_supported(profile)
    units = [u for u in model.units if not u.is_startup and (include_stdlib or not u.is_stdlib)]
    n_total = sum(1 for u in model.units if u.order is not None) or None
    doc = _load_doc()
    doc["total"] = n_total
    report = ApplyReport()
    with modblock.doc_session():  # parse the shared store once, not once per unit
        for i, u in enumerate(units):
            if ida_kernwin.user_cancelled():
                log.warn("initialisation view cancelled")
                break
            ida_kernwin.replace_wait_box(
                f"Camleon: initialisation {u.name} ({i + 1}/{len(units)})"
            )
            try:
                ui = analyze_unit_init(u, profile)
                if ui is None:
                    report.add_skip("unit without entry/module block")
                    continue
                sites = apply_unit_init(ui, n_total, profile, report)
                _clear_stale_sites(doc["sites"].get(u.name, []), set(sites))
                doc["sites"][u.name] = sorted(set(sites))
            except Exception as exc:  # noqa: BLE001 - one bad unit must not abort the run (C8)
                report.add_failure(None, f"{u.name}: {type(exc).__name__}: {exc}")
                continue
            doc["units"][u.name] = ui.to_json()
    _save_doc(doc)
    nfields = sum(len(d["fields"]) for d in doc["units"].values())
    ncalls = sum(len(d["calls"]) for d in doc["units"].values())
    log.info(
        f"initialisation view ({len(units)} units): {nfields} fields, {ncalls} side-effect "
        f"calls; {report.summary()}"
    )
    return report


def build_all_safe(
    model: ProgramModel, profile: abi.Profile | None = None, include_stdlib: bool = False
) -> ApplyReport | None:
    """:func:`build_all` that logs instead of raising (used from ``program._identify_all``)."""
    try:
        return build_all(model, profile, include_stdlib)
    except Exception as exc:  # noqa: BLE001 - never raise into IDA (contract C4)
        log.error(f"initialisation view failed: {exc!r}")
        return None


# --------------------------------------------------------------------------- choosers


def _jump(ea: int | None, what: str) -> None:
    if not ea:
        log.warn(f"no {what} address")
        return
    ida_kernwin.jumpto(ea)


class FieldChooser(ida_kernwin.Choose):
    """Fields of one unit; Enter -> store site, popup -> closure code / static value / entry."""

    def __init__(self, ui: UnitInit) -> None:
        super().__init__(
            f"Camleon: initialisation of {ui.unit}",
            [[c, w] for c, w in zip(init_view.FIELD_COLUMNS, (4, 24, 12, 56, 14), strict=True)],
            flags=ida_kernwin.Choose.CH_RESTORE,
        )
        self.ui = ui
        self.items = [init_view.field_cells(f) for f in ui.fields]
        self._cmds = {
            self.AddCommand(label, ida_kernwin.CHOOSER_POPUP_MENU): key
            for label, key in (
                ("Jump to closure code / callee", "code"),
                ("Jump to static value", "value"),
                ("Jump to entry", "entry"),
            )
        }

    def OnGetSize(self) -> int:
        return len(self.items)

    def OnGetLine(self, n: int) -> list[str]:
        return self.items[n]

    def OnSelectLine(self, n: int) -> tuple[int]:
        f = self.ui.fields[n]
        _jump(f.store_ea or self.ui.entry_ea, "store site")
        return (ida_kernwin.Choose.NOTHING_CHANGED,)

    def OnCommand(self, n: int, cmd_id: int) -> int:
        key = self._cmds.get(cmd_id)
        if key is not None and 0 <= n < len(self.ui.fields):
            if key == "entry":
                _jump(self.ui.entry_ea, "entry")
            else:
                _jump(init_view.field_jump_targets(self.ui.fields[n])[key], key)
        return ida_kernwin.Choose.NOTHING_CHANGED


class CallChooser(ida_kernwin.Choose):
    """Side-effect calls of one unit's entry; Enter -> the call instruction."""

    def __init__(self, ui: UnitInit, prefer_sep: str | None = None) -> None:
        super().__init__(
            f"Camleon: side effects of {ui.unit}",
            [[c, w] for c, w in zip(init_view.CALL_COLUMNS, (14, 48, 12), strict=True)],
            flags=ida_kernwin.Choose.CH_RESTORE,
        )
        self.ui = ui
        self.items = [init_view.call_cells(c, prefer_sep) for c in ui.side_effects]
        self._cmd = self.AddCommand("Jump to callee", ida_kernwin.CHOOSER_POPUP_MENU)

    def OnGetSize(self) -> int:
        return len(self.items)

    def OnGetLine(self, n: int) -> list[str]:
        return self.items[n]

    def OnSelectLine(self, n: int) -> tuple[int]:
        _jump(self.ui.side_effects[n].ea, "call")
        return (ida_kernwin.Choose.NOTHING_CHANGED,)

    def OnCommand(self, n: int, cmd_id: int) -> int:
        if cmd_id == self._cmd and 0 <= n < len(self.ui.side_effects):
            _jump(self.ui.side_effects[n].target, "callee")
        return ida_kernwin.Choose.NOTHING_CHANGED


class InitChooser(ida_kernwin.Choose):
    """One row per unit in ``caml_program`` order; Enter jumps to ``.entry``."""

    def __init__(
        self, inits: list[UnitInit], prefer_sep: str | None = None, total: int | None = None
    ) -> None:
        super().__init__(
            "Camleon: Unit initialisation",
            [[c, w] for c, w in zip(init_view.UNIT_COLUMNS, (4, 28, 18, 18, 14), strict=True)],
            flags=ida_kernwin.Choose.CH_RESTORE,
        )
        self.inits = init_view.sorted_units(inits)
        self.prefer_sep = prefer_sep
        self.total = total
        self.items = [init_view.unit_cells(u) for u in self.inits]
        self._cmds = {
            self.AddCommand(label, ida_kernwin.CHOOSER_POPUP_MENU): key
            for label, key in (
                ("Show fields", "fields"),
                ("Show side-effect calls", "calls"),
                ("Print summary to Output", "summary"),
            )
        }

    def OnGetSize(self) -> int:
        return len(self.items)

    def OnGetLine(self, n: int) -> list[str]:
        return self.items[n]

    def OnSelectLine(self, n: int) -> tuple[int]:
        _jump(self.inits[n].entry_ea, "entry")
        return (ida_kernwin.Choose.NOTHING_CHANGED,)

    def OnCommand(self, n: int, cmd_id: int) -> int:
        key = self._cmds.get(cmd_id)
        if key is None or not 0 <= n < len(self.inits):
            return ida_kernwin.Choose.NOTHING_CHANGED
        ui = self.inits[n]
        if key == "fields":
            FieldChooser(ui).Show()
        elif key == "calls":
            CallChooser(ui, self.prefer_sep).Show()
        else:
            log.info("\n" + summary_text(ui, self.total, self.prefer_sep))
        return ida_kernwin.Choose.NOTHING_CHANGED


def summary_text(ui: UnitInit, total_units: int | None = None, prefer_sep: str | None = None) -> str:
    return init_view.render_unit(
        ui, total_units=total_units, entry_name=_entry_name(ui.entry_ea), prefer_sep=prefer_sep
    )


# --------------------------------------------------------------------------- actions


def _model_and_profile() -> tuple[ProgramModel, abi.Profile] | None:
    profile = prepare_profile()
    if profile is None:
        return None
    try:
        return get_program_model(), profile
    except CamleonAnalysisError as exc:
        log.error(f"program model: {exc}")
        return None


def build_init_view() -> None:
    """Action: (re)build the initialisation summaries and comments of every user unit."""
    got = _model_and_profile()
    if got is None:
        return
    model, profile = got
    ida_kernwin.show_wait_box("Camleon: initialisation view...")
    try:
        build_all_safe(model, profile, include_stdlib=False)
    finally:
        ida_kernwin.hide_wait_box()


def show_init_view() -> None:
    """Action: chooser "Unit initialisation" (builds the view first if there is none)."""
    try:
        if not unit_inits():
            build_init_view()
        inits = unit_inits()
        if not inits:
            log.warn("no initialisation data: run Identify All Units first")
            return
        InitChooser(inits, detect_idb_profile().symbol_sep, total_units()).Show()
    except Exception as exc:  # noqa: BLE001 - never raise into IDA (contract C4)
        log.error(f"initialisation view failed: {exc!r}")
