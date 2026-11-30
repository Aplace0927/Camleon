"""Whole-program model on the IDA side: discovery, persistence (C9), actions.

Analysis: ``build_program_model`` (reads the IDB, no mutation).
Persistence: netnode ``$ camleon`` holds ONE json blob ``{"schema": N, "program": {...}, ...}``;
other features add their own top-level keys through ``load_store`` / ``save_store``. ``schema``
is the IDB upgrade level (``src/core/migrate.py``, ``src/modules/migrate.py``): ``load_store``
reads every level up to the current one, ``save_store`` keeps the level it loaded (a store that
does not exist yet starts at the current one), only the migration steps raise it.
Other work packages should call ``get_program_model()`` (lazy: loads, or builds + saves).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import time
from typing import Any, Iterator

import ida_funcs
import ida_ida
import ida_kernwin
import ida_netnode
import ida_segment
import idaapi
import idautils

from src.core.abi import Profile
from src.core.errors import CamleonAnalysisError
from src.core.migrate import CURRENT_SCHEMA, valid_schema
from src.core.program import ProgramModel, Unit, discover_units
from src.core.report import ApplyReport
from src.ida import log
from src.ida.reader import IdaReader
from src.modules.symbol import detect_idb_profile, identify_range, prepare_profile

NETNODE_NAME = "$ camleon"
_BLOB_TAG = "J"  # netnode blob tag for the json store
_MODEL_KEY = "program"


# --------------------------------------------------------------------------- analysis


def caml_program_calls(program_ea: int) -> list[int]:
    """Direct call targets inside the function at ``program_ea``, in address order.

    ``caml_program`` is ``entry`` of each unit followed by ``caml_globals_inited++``
    (cmm_helpers.ml entry_point), so these are the unit ``entry`` functions in link order.
    """
    if ida_funcs.get_func(program_ea) is None:
        return []
    out: list[int] = []
    for head in idautils.FuncItems(program_ea):
        if idaapi.is_call_insn(head):
            refs = list(idautils.CodeRefsFrom(head, False))
            if refs:
                out.append(refs[0])
    return out


def _all_names() -> dict[str, int]:
    return {name: ea for ea, name in idautils.Names()}


def text_range_of(model: ProgramModel) -> tuple[int, int]:
    """Segment (``.text``) holding the first unit's code, ``(0, 0)`` if there is none (WP3.3)."""
    ea = next((u.code[0] for u in model.units if u.code[0] < u.code[1]), None)
    seg = ida_segment.getseg(ea) if ea is not None else None
    return (seg.start_ea, seg.end_ea) if seg is not None else (0, 0)


def with_text_range(model: ProgramModel) -> ProgramModel:
    """``model`` with ``text_range`` filled in (models stored before WP3.3 lack it)."""
    if model.text_range != (0, 0):
        return model
    return dataclasses.replace(model, text_range=text_range_of(model))


def build_program_model() -> ProgramModel:
    """Discover the compilation units of the open IDB (works on stripped binaries)."""
    reader = IdaReader()
    symbols = _all_names()
    profile = detect_idb_profile()
    model = discover_units(reader, symbols, profile)
    startup = model.unit_named("_startup")
    program_ea = symbols.get("caml_program") or (startup.entry if startup else None)
    if program_ea is not None:
        calls = caml_program_calls(program_ea)
        if calls:
            model = discover_units(reader, symbols, profile, entry_call_order=calls)
    return with_text_range(model)


# --------------------------------------------------------------------------- persistence


def _node(create: bool) -> ida_netnode.netnode | None:
    node = ida_netnode.netnode(NETNODE_NAME, 0, create)
    return node if ida_netnode.exist(node) or create else None


def _read_doc() -> dict[str, Any] | None:
    """The raw json document, ``None`` when absent or unreadable."""
    node = _node(False)
    raw = node.getblob(0, _BLOB_TAG) if node is not None else None
    if not raw:
        return None
    try:
        doc = json.loads(bytes(raw).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        log.warn(f"{NETNODE_NAME}: unreadable blob, ignoring")
        return None
    return doc if isinstance(doc, dict) else None


def load_store() -> dict[str, Any]:
    """The whole ``$ camleon`` json document (``{}`` when absent, unreadable or too new)."""
    doc = _read_doc()
    if doc is None:
        return {}
    if valid_schema(doc.get("schema")) is None:
        log.warn(f"{NETNODE_NAME}: unsupported store schema {doc.get('schema')!r}, ignoring")
        return {}
    return doc


def store_schema() -> int | None:
    """Upgrade level written in the store (may exceed the current one); ``None`` if no store."""
    doc = _read_doc()
    raw = doc.get("schema") if doc is not None else None
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else None


def save_store(doc: dict[str, Any]) -> None:
    """Write the store. The ``schema`` of ``doc`` is kept (new stores start at the current one)."""
    existing = store_schema()
    if existing is not None and existing > CURRENT_SCHEMA:
        # written by a newer Camleon: load_store() returned {} for it, so writing now would
        # replace that data with a partial document. Refuse instead of losing it.
        raise CamleonAnalysisError(
            None,
            f"{NETNODE_NAME} was written by a newer Camleon (schema {existing} > "
            f"{CURRENT_SCHEMA}); update the plugin instead of overwriting it",
        )
    node = _node(True)
    assert node is not None
    doc = {**doc, "schema": valid_schema(doc.get("schema")) or CURRENT_SCHEMA}
    data = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    if not node.setblob(data, 0, _BLOB_TAG):
        raise CamleonAnalysisError(None, f"cannot write {NETNODE_NAME}")


def save_model(model: ProgramModel) -> None:
    save_store({**load_store(), _MODEL_KEY: model.to_json()})


def load_model() -> ProgramModel | None:
    """The persisted model, or ``None`` if there is none (or its schema is unsupported)."""
    d = load_store().get(_MODEL_KEY)
    if d is None:
        return None
    try:
        return ProgramModel.from_json(d)
    except (CamleonAnalysisError, KeyError, TypeError, ValueError) as exc:
        log.warn(f"stored program model unusable ({exc}); rebuild it")
        return None


def get_program_model(rebuild: bool = False) -> ProgramModel:
    """Lazy accessor for other features: stored model, else build + save."""
    model = None if rebuild else load_model()
    if model is None:
        model = build_program_model()
        save_model(model)
    return model


# --------------------------------------------------------------------------- actions


def _fmt_range(r: tuple[int, int]) -> str:
    return f"{log.fmt_ea(r[0])}-{log.fmt_ea(r[1])} ({r[1] - r[0]:#x})"


def _fmt_opt(ea: int | None) -> str:
    return log.fmt_ea(ea) if ea is not None else "-"


def describe_unit(u: Unit) -> str:
    kind = "startup" if u.is_startup else "stdlib" if u.is_stdlib else "user"
    order = f"#{u.order}" if u.order is not None else "  -"
    return (
        f"{order:>4} {u.name} [{kind}] code {_fmt_range(u.code)} data {_fmt_range(u.data)} "
        f"entry {_fmt_opt(u.entry)} module {_fmt_opt(u.module_block)}"
    )


def rebuild_program_model() -> None:
    """Action: discover units, store them in the IDB, log a per-unit summary."""
    if not ida_ida.inf_is_64bit():
        log.error("Camleon targets 64-bit OCaml binaries")
        return
    try:
        model = build_program_model()
    except CamleonAnalysisError as exc:
        log.error(f"program model: {exc}")
        return
    save_model(model)
    user = model.user_units()
    log.info(
        f"program model: {len(model.units)} units ({len(user)} user), profile "
        f"{model.profile_name}, runtime {[_fmt_range(r) for r in model.runtime_ranges]}"
    )
    for u in sorted(model.units, key=lambda u: (u.order is None, u.order or 0)):
        log.info(describe_unit(u))


def identify_units(
    model: ProgramModel, include_stdlib: bool, profile: Profile | None = None
) -> ApplyReport:
    """Run ``identify_range`` over the data range of each selected unit; merged report."""
    profile = profile or detect_idb_profile()
    units = [u for u in model.units if include_stdlib or not u.is_stdlib]
    total = ApplyReport()
    for i, u in enumerate(units):
        if ida_kernwin.user_cancelled():
            log.warn("identify cancelled")
            break
        ida_kernwin.replace_wait_box(f"Camleon: {u.name} ({i + 1}/{len(units)})")
        if u.data[0] >= u.data[1]:
            total.add_skip("unit without data range")
            continue
        total.merge(identify_range(u.data[0], u.data[1], profile))
    log.info(
        f"identify all units ({len(units)} units, stdlib={'yes' if include_stdlib else 'no'}): "
        f"{total.summary()}"
    )
    return total


LAST_TIMINGS: dict[str, float] = {}  # stage name -> seconds of the last Identify All run


@contextlib.contextmanager
def _stage(name: str) -> Iterator[None]:
    """Time one Identify stage (kept in ``LAST_TIMINGS``, logged when it takes >= 1 s)."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        LAST_TIMINGS[name] = dt
        if dt >= 1.0:
            log.info(f"identify stage {name}: {dt:.1f}s")


def _identify_all(include_stdlib: bool) -> ApplyReport | None:
    LAST_TIMINGS.clear()
    with _stage("prepare_profile"):
        profile = prepare_profile()  # refuses OCaml 4.x, declares types, applies runtime sigs
    if profile is None:
        return None
    try:
        with _stage("program_model"):
            model = get_program_model()
    except CamleonAnalysisError as exc:
        log.error(f"program model: {exc}")
        return None
    ida_kernwin.show_wait_box("Camleon: identifying units...")
    try:
        from src.modules import code_begin  # Phase 2 / N5: real name of the function behind code_begin

        # Phase 2 / N12: make code of the bytes at frametable return addresses (before anything
        # reads the function bodies; may add the functions IDA only reaches through that code)
        from src.modules import code_repair

        ida_kernwin.replace_wait_box("Camleon: repairing code at frametable return addresses...")
        with _stage("code_repair"):
            code_repair.repair_program_safe(model)
        with _stage("code_begin"):
            code_begin.recover_hidden_names(model, profile)
        with _stage("identify_units"):
            report = identify_units(model, include_stdlib, profile)
        # WP1.5: OCamlModule_<Unit> structs with recovered binding names (idempotent).
        from src.modules import modblock

        with _stage("modblock"):
            modblock.name_module_fields(model, profile, include_stdlib)
        # WP2.1: OCaml prototypes for every function (closure blocks/allocations, call sites).
        from src.modules import proto

        ida_kernwin.replace_wait_box("Camleon: recovering prototypes...")
        with _stage("prototypes"):
            proto.apply_prototypes_all(model, profile, include_stdlib)
        # WP3.5: per-unit initialisation summaries (comments on .entry and store sites).
        from src.modules import init_view

        ida_kernwin.replace_wait_box("Camleon: initialisation summaries...")
        with _stage("init_view"):
            init_view.build_all_safe(model, profile, include_stdlib)
        # WP2.3: type r14/r15 lvars as Caml_state / young_ptr (needs prototypes from identify;
        # idempotent; no-op without Hex-Rays).
        from src.modules import hexrays_regs

        ida_kernwin.replace_wait_box("Camleon: typing Caml_state/young_ptr...")
        with _stage("regs_types"):
            hexrays_regs.apply_register_types_all(model, profile, include_stdlib)
        # WP3.4: per-unit folders in the Functions window (idempotent, never raises).
        from src.modules import program_ui

        ida_kernwin.replace_wait_box("Camleon: organising the Functions window...")
        with _stage("function_folders"):
            program_ui.organize_functions_safe(model)
        # WP4.5: GC frame / source-location comments at call sites (idempotent, never raises).
        from src.modules import frametable

        ida_kernwin.replace_wait_box("Camleon: annotating frametables...")
        with _stage("frametables"):
            (
                frametable.annotate_frametables_all_with_stdlib
                if include_stdlib
                else frametable.annotate_frametables_all
            )()
        # WP2.6: type propagation (hooks only, nothing persisted per function; needs the
        # frametable index just built). Default-on like the r14/r15 typing.
        from src.modules import infer_apply

        with _stage("hooks"):
            infer_apply.enable()
            # Phase 2 / N3: C calls as direct calls (hooks only, default-on like the views above)
            from src.modules import hexrays_ccall

            hexrays_ccall.enable()
            # Phase 2 / S2: exceptions as values (hooks only, default-on like the views above)
            from src.modules import hexrays_exn

            hexrays_exn.enable()
            # Phase 2 / S8: tag names (hooks only, default-on like the views above)
            from src.modules import hexrays_tags

            hexrays_tags.enable()
            # Phase 2 / S7: Field(x, i) for block accesses (hooks only, default-on)
            from src.modules import hexrays_fields

            hexrays_fields.enable()
            # Phase 2 / S3: structure of `match` on variants (hooks only, default-on)
            from src.modules import hexrays_match

            hexrays_match.enable()
            # Phase 2 / S5: effect handlers (hooks only, default-on)
            from src.modules import hexrays_effects

            hexrays_effects.enable()
        # Phase 2 / S7: code xrefs for closure calls with a statically known callee
        from src.modules import envfields

        with _stage("closure_xrefs"):
            envfields.forget()
            envfields.link_closure_calls_safe()
        from src.modules import dock  # U1: remember this run for the dock header

        dock.record_identify(report, include_stdlib)
        return report
    finally:
        ida_kernwin.hide_wait_box()


def identify_all_units() -> None:
    """Action: Identify closures/strings in every non-stdlib unit's data range."""
    _identify_all(include_stdlib=False)


def identify_all_units_with_stdlib() -> None:
    """Action: same, including Stdlib/Camlinternal*/Std_exit and the startup unit."""
    _identify_all(include_stdlib=True)
