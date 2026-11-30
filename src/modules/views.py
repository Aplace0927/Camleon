"""Registry of the Hex-Rays views Camleon offers, plus the presets built on it (U1, U3).

One row per view (:data:`VIEWS`): the dock builds its checkboxes from it, the presets
("Readable" / "Plain") switch the rows flagged ``readable`` on/off, and a future view only
needs a new :class:`View` row (``register_view``; modules that do not exist yet are skipped).

Everything here is IDA-free at import time: the view modules are imported lazily through a
*resolver* (``importlib.import_module`` by default), so the logic is unit-testable with fakes.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

Resolver = Callable[[str], Any]


@dataclass(frozen=True, slots=True)
class View:
    key: str
    label: str
    tooltip: str
    module: str  # dotted module path, imported lazily
    enable_fn: Callable[[Any], Any]  # module -> truthy when active afterwards (persists)
    disable_fn: Callable[[Any], Any]  # module -> None (persists)
    is_on_fn: Callable[[Any], bool]  # module -> live state
    readable: bool = True  # part of the "Readable" preset


def _flag_enable(mod: Any) -> bool:
    """``install()`` + remember in the IDB, like the modules' own ``toggle()``."""
    if mod.install():
        mod._store(True)
        return True
    return False


def _flag_disable(mod: Any) -> None:
    mod.uninstall()
    mod._store(False)


VIEWS: list[View] = [
    View(
        "clean", "Clean decompilation",
        "Hide GC/stack plumbing; show CAML_ALLOC and try/with handlers",
        "src.modules.hexrays_gc",
        lambda m: m.install(persist=True), lambda m: m.uninstall(persist=True),
        lambda m: m.is_installed(),
    ),
    View(
        "int", "OCaml int view",
        "Tagged ints as ints: ml_add, Long_val, Is_long, Field...",
        "src.modules.hexrays_untag", _flag_enable, _flag_disable, lambda m: m.is_installed(),
    ),
    View(
        "closure", "Closure call view",
        "Closure calls as APPLY(f, x...), partial applications as PARTIAL(f, x...)",
        "src.modules.hexrays_closure", _flag_enable, _flag_disable, lambda m: m.is_installed(),
    ),
    View(
        "regs", "r14/r15 typing",
        "Type r14 as Caml_state * and r15 as young_ptr",
        "src.modules.hexrays_regs", _flag_enable, _flag_disable, lambda m: m.is_installed(),
    ),
    View(
        "infer", "Type propagation",
        "GC-root locals as value, closure env parameters as their closure struct",
        "src.modules.infer_apply", _flag_enable, _flag_disable, lambda m: m.is_installed(),
    ),
    View(  # Phase 2 / N3
        "ccall", "C call view",
        "caml_c_call(f, a...) / caml_c_call_stack_args shown as direct calls f(a...)",
        "src.modules.hexrays_ccall", _flag_enable, _flag_disable, lambda m: m.is_installed(),
    ),
    View(  # Phase 2 / S2
        "exn", "Exception view",
        "RAISE(My_error(\"x\", n)), RERAISE(exn), Exn_id/Exn_arg in handlers, predefined exceptions named, try coverage",
        "src.modules.hexrays_exn", _flag_enable, _flag_disable, lambda m: m.is_installed(),
    ),
    View(  # Phase 2 / S8
        "tags", "Tag names",
        "Block tags by name (Double_tag, Closure_tag, No_scan_tag...) in CAML_ALLOC / Tag_val / header compares; CLOSINFO(arity, startenv)",
        "src.modules.hexrays_tags", _flag_enable, _flag_disable, lambda m: m.is_installed(),
    ),
    View(  # Phase 2 / S7
        "fields", "Block field view",
        "Block accesses as Field(x, i), loads and stores; typed environments keep env->name",
        "src.modules.hexrays_fields", _flag_enable, _flag_disable, lambda m: m.is_installed(),
    ),
    View(  # Phase 2 / S3
        "match", "Match view",
        "Pattern matching on variants: summary of the constant constructors / tags / arities at each Is_long / Tag_val test, case comments, Val_long(k) constants, string match constants as STR8(\"..\")",
        "src.modules.hexrays_match", _flag_enable, _flag_disable, lambda m: m.is_installed(),
    ),
    View(  # Phase 2 / S5
        "effects", "Effects view",
        "OCaml 5 effects: PERFORM(Get()), REPERFORM(eff, k), CONTINUE(k, v) / DISCONTINUE(k, exn), MATCH_WITH / TRY_WITH(f, x, handler) with the handler closures named",
        "src.modules.hexrays_effects", _flag_enable, _flag_disable, lambda m: m.is_installed(),
    ),
]

PRESETS: dict[str, str] = {"readable": "Readable", "plain": "Plain Hex-Rays"}


def register_view(view: View) -> None:
    """Add (or replace, by key) a view; the dock and the presets pick it up."""
    for i, v in enumerate(VIEWS):
        if v.key == view.key:
            VIEWS[i] = view
            return
    VIEWS.append(view)


def _module(view: View, resolver: Resolver) -> Any | None:
    try:
        return resolver(view.module)
    except ImportError:
        return None  # view not shipped in this checkout


def available_views(resolver: Resolver = importlib.import_module) -> list[View]:
    """The registered views whose module exists."""
    return [v for v in VIEWS if _module(v, resolver) is not None]


def view_state(view: View, resolver: Resolver = importlib.import_module) -> bool:
    mod = _module(view, resolver)
    if mod is None:
        return False
    try:
        return bool(view.is_on_fn(mod))
    except Exception:  # noqa: BLE001 - a broken view reads as off
        return False


def states(resolver: Resolver = importlib.import_module) -> dict[str, bool]:
    return {v.key: view_state(v, resolver) for v in available_views(resolver)}


def preset_targets(preset: str, views: Iterable[View] | None = None) -> dict[str, bool]:
    """Desired state of every view for ``preset`` (``readable`` or ``plain``)."""
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}")
    chosen = VIEWS if views is None else views
    return {v.key: (v.readable if preset == "readable" else False) for v in chosen}


def plan(current: Mapping[str, bool], target: Mapping[str, bool]) -> list[tuple[str, bool]]:
    """Ordered ``(key, wanted)`` steps that change ``current`` into ``target`` (no-ops dropped)."""
    return [(k, want) for k, want in target.items() if k in current and current[k] != want]


def set_view(view: View, on: bool, resolver: Resolver = importlib.import_module) -> bool:
    """Switch one view; True when it is in the requested state afterwards. Never raises."""
    mod = _module(view, resolver)
    if mod is None:
        return False
    try:
        if on:
            view.enable_fn(mod)
        else:
            view.disable_fn(mod)
        return view_state(view, resolver) == on
    except Exception as exc:  # noqa: BLE001 - contract C4
        _log("error", f"view '{view.key}': {type(exc).__name__}: {exc}")
        return False


def apply_preset(
    preset: str,
    resolver: Resolver = importlib.import_module,
    refresh: Callable[[], Any] | None = None,
) -> dict[str, bool]:
    """Apply a preset; refresh the pseudocode windows once. Returns the final states."""
    views = available_views(resolver)
    steps = plan(states(resolver), preset_targets(preset, views))
    by_key = {v.key: v for v in views}
    for key, want in steps:
        set_view(by_key[key], want, resolver)
    if steps and refresh is not None:
        try:
            refresh()
        except Exception as exc:  # noqa: BLE001
            _log("debug", f"refresh failed: {exc!r}")
    return states(resolver)


def restore_all() -> None:
    """Re-install the views the IDB had left ON (plugin start-up; never raises, contract C4)."""
    try:
        import ida_hexrays

        if not ida_hexrays.init_hexrays_plugin():
            return
        from src.ida import hx_cmts

        hx_cmts.install()  # purge generated comments even when every view is off (N14)
        from src.modules import hexrays_gc

        hexrays_gc.restore_from_store()
        for name in ("hexrays_untag", "hexrays_closure", "hexrays_regs", "infer_apply", "hexrays_ccall",
                     "hexrays_exn", "hexrays_tags", "hexrays_fields", "hexrays_match", "hexrays_effects",
                     "hexrays_interact"):  # Phase 2 / U2: hover hints, double click, popup (no toggle)
            importlib.import_module(f"src.modules.{name}").restore()
    except Exception as exc:  # noqa: BLE001
        _log("error", f"restoring Hex-Rays views failed: {exc}")


# --------------------------------------------------------------------------- formatting


def format_profile(name: str | None, supported: bool, found_ocaml: bool) -> str:
    """Header line of the dock for a detected profile name."""
    if not found_ocaml:
        return "not OCaml 5 (no OCaml symbols found)"
    if not supported:
        return f"OCaml {name}: not supported (4.x)"
    return f"OCaml {name}"


def format_identify(rec: Mapping[str, Any] | None) -> str:
    """One-line summary of the stored last Identify All run (``dock.last_identify``)."""
    if not rec:
        return "never run"
    import time

    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(rec.get("time", 0))))
    scope = "incl. Stdlib" if rec.get("stdlib") else "user units"
    return (
        f"{when} ({scope}): ok={rec.get('ok', 0)} skipped={rec.get('skipped', 0)} "
        f"failed={rec.get('failed', 0)}"
    )


# --------------------------------------------------------------------------- actions


def _log(level: str, msg: str) -> None:
    try:
        from src.ida import log

        getattr(log, level)(msg)
    except Exception:  # noqa: BLE001 - e.g. outside IDA
        pass


def _hexrays_ok() -> bool:
    try:
        import ida_hexrays

        return bool(ida_hexrays.init_hexrays_plugin())
    except Exception:  # noqa: BLE001
        return False


def _refresh() -> None:
    from src.ida import hexrays_views

    hexrays_views.refresh_all()


def _run_preset(preset: str) -> None:
    if not _hexrays_ok():
        _log("error", "Hex-Rays decompiler not available: views are not applied")
        return
    final = apply_preset(preset, refresh=_refresh)
    on = ", ".join(k for k, v in final.items() if v) or "none"
    _log("info", f"{PRESETS[preset]} preset applied; views on: {on}")


def readable_preset() -> None:
    """Action: clean decompilation + int + closure + r14/r15 + type propagation, refresh all."""
    _run_preset("readable")


def plain_preset() -> None:
    """Action: every Camleon Hex-Rays view off (plain Hex-Rays output)."""
    _run_preset("plain")
