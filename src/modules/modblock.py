"""Module block structs ``OCamlModule_<Unit>`` with recovered binding names (WP1.5).

``camlFoo`` (tag 0, one word per top-level binding) becomes
``struct OCamlModule_Foo { value <binding>; ... }`` so Hex-Rays prints ``camlFoo.risky``
instead of ``*(_QWORD *)(camlFoo + 16)``. Recovery logic is pure (``src.core.modblock``); this
module reads the IDB, applies the struct, and stores the recovered list in the netnode store
under key ``"modblock"`` for later work packages (WP3.5): :func:`module_fields`.

Ownership (contract C5/C6): a struct ``OCamlModule_<Unit>`` is only replaced when Camleon
created it (type comment marker, mirrored in the store); a user rename of a member
(anything that is neither ``field_<i>`` nor a name we generated) is carried over; a type the
user set on ``camlFoo`` itself is never overwritten.
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import Iterator

import ida_bytes
import ida_funcs
import ida_kernwin
import ida_nalt
import ida_typeinf
import idautils

from src.core import abi, cnames, modblock
from src.core.abi import Profile
from src.core.errors import CamleonAnalysisError
from src.core.modblock import EntryTrace, ModuleField
from src.core.program import ProgramModel, Unit
from src.core.report import ApplyReport
from src.ida import log, types
from src.ida.insn import decode_with_names
from src.ida.reader import IdaReader
from src.modules import mlvalue, objects, submod
from src.modules.program import get_program_model, load_store, save_store
from src.modules.symbol import detect_idb_profile, prepare_profile

STORE_KEY = "modblock"
STORE_VERSION = 1
FIELD_TYPE = "value"
# Type comment that marks a struct as created by Camleon (safe to regenerate).
MARKER = "Camleon module block"


# --------------------------------------------------------------------------- store


# The whole ``$ camleon`` json document is parsed by ``load_store`` and rewritten by
# ``save_store``. With frametables stored it is megabytes, so doing that per unit made Identify
# quadratic in the number of units (field report N2: +50 s on a 15 MB binary). Inside
# :func:`doc_session` the "modblock" section is loaded once and written once, on exit.
_session: dict | None = None
_session_dirty = False


def _read_doc() -> dict:
    doc = load_store().get(STORE_KEY)
    if not isinstance(doc, dict) or doc.get("version") != STORE_VERSION:
        return {"version": STORE_VERSION, "units": {}, "functors": {}}
    doc.setdefault("units", {})
    doc.setdefault("functors", {})  # Phase 2 / S4: functor argument decisions (key = code ea)
    return doc


def _load_doc() -> dict:
    return _session if _session is not None else _read_doc()


def _save_doc(doc: dict) -> None:
    global _session_dirty
    if _session is not None:
        _session_dirty = True  # written by doc_session() on exit (doc is the session object)
        return
    save_store({**load_store(), STORE_KEY: doc})


@contextlib.contextmanager
def doc_session() -> Iterator[None]:
    """Load the section once for many :func:`module_fields`/:func:`name_unit` calls (re-entrant)."""
    global _session, _session_dirty
    if _session is not None:
        yield
        return
    _session, _session_dirty = _read_doc(), False
    try:
        yield
    finally:
        doc, dirty, _session, _session_dirty = _session, _session_dirty, None, False
        if dirty:
            save_store({**load_store(), STORE_KEY: doc})


def module_fields(unit_name: str) -> list[ModuleField]:
    """Fields recorded for ``unit_name`` by the last run (``[]`` if never analysed).

    Each :class:`~src.core.modblock.ModuleField` has ``index``, ``name`` (the struct member
    name), ``source`` (how it was named; ``"fallback"`` = ``field_<i>``), ``kind`` and the
    address of the static value when known. WP3.5 builds the initialisation view from this.
    """
    rec = _load_doc()["units"].get(unit_name)
    if not rec:
        return []
    out: list[ModuleField] = []
    for i, name, source, kind, value in rec["fields"]:
        out.append(ModuleField(i, name, source, kind, value))
    return out


def unit_modules(unit_name: str) -> tuple[dict[str, dict], list[dict]]:
    """Phase 2 / S4 records of ``unit_name``: ``(sub-module structs, functor applications)``.

    Sub-modules: ``{struct name: {"names", "origin", "slot", "ea", "path", "functor", "fields"}}``;
    applications: ``[{"slot", "callee", "target", "display", "call", "args": [[label, names]]}]``.
    """
    rec = _load_doc()["units"].get(unit_name) or {}
    return dict(rec.get("subs") or {}), list(rec.get("apps") or [])


def module_block_ea(unit_name: str) -> int | None:
    """Address of ``camlUnit`` as recorded by the last run."""
    rec = _load_doc()["units"].get(unit_name)
    return rec["block"] if rec else None


# --------------------------------------------------------------------------- analysis


def _block_address(unit: Unit, reader: IdaReader) -> int | None:
    if unit.module_block is not None:
        return unit.module_block
    return reader.name_ea(f"caml{unit.name}")


def _existing_member_names(tname: str) -> list[str] | None:
    """Member names of ``tname``; ``None`` if the type is absent or not a struct."""
    tif = types.get_named_tinfo(tname)
    if tif is None:
        return None
    udt = ida_typeinf.udt_type_data_t()
    if not tif.get_udt_details(udt):
        return None
    return [m.name for m in udt]


def _is_ours(tname: str) -> bool:
    tif = types.get_named_tinfo(tname)
    if tif is None:
        return False
    try:
        cmt = tif.get_type_cmt()
    except Exception:  # noqa: BLE001 - older/newer API shapes
        return False
    if isinstance(cmt, tuple):
        cmt = cmt[-1]
    return isinstance(cmt, str) and cmt.startswith(MARKER)


def _user_renames(unit: str, tname: str, previous: list[str] | None) -> dict[int, str]:
    """Members of our existing struct whose name is neither ``field_<i>`` nor ours."""
    cur = _existing_member_names(tname)
    if cur is None or not _is_ours(tname):
        return {}
    keep: dict[int, str] = {}
    for i, name in enumerate(cur):
        gen = previous[i] if previous and i < len(previous) else None
        if name == modblock.fallback_name(i) or name == gen:
            continue
        # a generated name may also be the dedup form of a recovered one: ``f_3``; accept the
        # previous-run name only. Anything else was typed by a human.
        keep[i] = name
    return keep


@dataclasses.dataclass(slots=True)
class UnitAnalysis:
    """Everything one unit's module block analysis found (no IDB mutation)."""

    block: int
    fields: list[ModuleField]
    subs: submod.UnitSubs = dataclasses.field(default_factory=submod.UnitSubs)


def analyze_unit_full(
    unit: Unit,
    profile: Profile,
    keep: dict[int, str] | None = None,
    model: ProgramModel | None = None,
) -> UnitAnalysis | None:
    """Fields and sub-modules of ``unit`` (no IDB mutation). ``None`` if no module block."""
    reader = IdaReader()
    block = _block_address(unit, reader)
    if block is None:
        return None
    insns, names = ([], {})
    if unit.entry is not None:
        insns, names = decode_with_names(unit.entry)
    nfields = modblock.module_block_size(reader, block)
    trace = EntryTrace()
    values = modblock.module_values(reader, block, nfields, insns, names, trace)
    infos = modblock.best_values(values[0], values[1], nfields)
    subs = submod.analyze(unit, profile, reader, nfields, infos, trace, insns, names, model)
    fields = modblock.analyze_module_block(
        reader, unit.name, block, insns, names, prefer_sep=profile.symbol_sep, keep=keep,
        extra_hints=subs.hints, values=values,
    )
    return UnitAnalysis(block, fields, subs)


def analyze_unit(
    unit: Unit, profile: Profile, keep: dict[int, str] | None = None
) -> tuple[int, list[ModuleField]] | None:
    """Recover the module fields of ``unit`` (no IDB mutation). ``None`` if no module block."""
    res = analyze_unit_full(unit, profile, keep)
    return (res.block, res.fields) if res is not None else None


# --------------------------------------------------------------------------- application


def _mark(tname: str, text: str = "struct of the top-level bindings of this unit") -> None:
    tif = types.get_named_tinfo(tname)
    if tif is None:
        return
    try:
        tif.set_type_cmt(f"{MARKER}: {text}")
    except Exception as exc:  # noqa: BLE001
        log.debug(f"cannot set type comment on {tname}: {exc}")


def _unparsable_names(names: list[str]) -> set[str]:
    """Names the IDA type parser rejects as a member name (quiet probe, one struct each)."""
    bad: set[str] = set()
    probe = "OCamlModule__camleon_probe"
    flags = ida_typeinf.PT_SIL | ida_typeinf.PT_REPLACE
    for n in dict.fromkeys(names):
        decl = f"struct {probe} {{ {FIELD_TYPE} {n}; }};"
        if ida_typeinf.parse_decls(types.til(), decl, None, flags) != 0:
            bad.add(n)
    if types.type_exists(probe):
        ida_typeinf.del_named_type(types.til(), probe, ida_typeinf.NTF_TYPE)
    return bad


def _rename(fields: list[ModuleField], bad: set[str]) -> list[ModuleField]:
    """``fields`` with the names in ``bad`` suffixed by ``_`` (kept unique)."""
    if not bad:
        return fields
    taken = {f.name for f in fields}
    out: list[ModuleField] = []
    for f in fields:
        if f.name in bad:
            new = f.name + "_"
            while new in taken:
                new += "_"
            taken.add(new)
            log.debug(f"module field {f.name!r} is not a valid member name for IDA: {new!r}")
            f = dataclasses.replace(f, name=new)
        out.append(f)
    return out


def _member_decl(f: ModuleField, name: str, ptr: dict[int, str] | None) -> str:
    """``value name`` or, for a sub-module member (S4), ``OCamlModule_<..> *name``."""
    if ptr and f.index in ptr:
        return f"{ptr[f.index]} *{name}"
    return f"{FIELD_TYPE} {name}"


def _declare(
    tname: str, fields: list[ModuleField], ptr: dict[int, str] | None = None
) -> list[ModuleField] | None:
    """Declare the struct; returns the fields as declared (renamed when a name was rejected).

    ``ptr`` (Phase 2 / S4): ``index -> struct name`` of members that point to a sub-module block.
    """
    fields = _rename(fields, {f.name for f in fields} & cnames.RESERVED)
    if types.ensure_struct(tname, [_member_decl(f, f.name, ptr) for f in fields]):
        return fields
    fixed = _rename(fields, _unparsable_names([f.name for f in fields]))
    if fixed is not fields and types.ensure_struct(
        tname, [_member_decl(f, f.name, ptr) for f in fixed]
    ):
        return fixed
    log.warn(f"{tname}: declaration with recovered names failed, using generic field names")
    if types.ensure_struct(
        tname, [_member_decl(f, modblock.fallback_name(f.index), ptr) for f in fields]
    ):
        return fields
    return None


def _may_retype(ea: int, tname: str) -> bool:
    """False if the user put their own type on ``ea`` (only our struct / weak guesses go)."""
    tif = ida_typeinf.tinfo_t()
    if not ida_nalt.get_tinfo(tif, ea):
        return True
    if tif.dstr() == tname:
        return True
    if not ida_nalt.is_userti(ea):
        return True  # decompiler guess
    if tif.dstr().startswith(objects.BLOCK_PREFIX):
        return True  # WP1.2's generic shape struct: a module block is more specific

    # User-set but meaningless: raw arrays/ints (what a hand-typed ``value x[8]`` looks like).
    return bool(tif.is_array() or tif.is_scalar()) and not tif.is_ptr()


def apply_module_fields(
    unit: Unit,
    block: int,
    fields: list[ModuleField],
    report: ApplyReport | None = None,
    ptr: dict[int, str] | None = None,
) -> bool:
    """Declare ``OCamlModule_<Unit>``, type ``camlUnit`` and its header; True on success.

    ``ptr`` (S4): ``slot -> sub-module struct`` for the members that point to a sub-module block.
    """
    report = report if report is not None else ApplyReport()
    tname = modblock.type_name(unit.name)
    if types.type_exists(tname) and not _is_ours(tname):
        report.add_skip("struct exists and is not Camleon's")
        log.warn(f"{tname} exists and was not created by Camleon: left alone")
        return False
    declared = _declare(tname, fields, ptr)
    if declared is None:
        report.add_failure(block, f"declare {tname}")
        return False
    fields[:] = declared  # names as declared (the caller stores them)
    _mark(tname)
    if not _may_retype(block, tname):
        log.info(f"{log.fmt_ea(block)}: user-set type kept (not applying {tname})")
        report.add_skip("user-set type on module block")
        return False
    if not types.apply_named_type(block, tname):
        report.add_failure(block, f"apply {tname}")
        return False
    name = mlvalue.block_name(block) or f"caml{unit.name}"
    mlvalue.apply_block_header(block, name)
    _set_module_comment(block, unit, fields)
    report.add_ok()
    return True


def module_comment(unit: Unit, fields: list[ModuleField]) -> str:
    """Repeatable comment for ``camlUnit``: the static image holds placeholders, not values."""
    named = sum(1 for f in fields if f.name != modblock.fallback_name(f.index))
    entry = f" by {log.fmt_ea(unit.entry)}" if unit.entry else ""
    return (
        f"{objects.MODULE_COMMENT_PREFIX}{unit.name}: {len(fields)} fields "
        f"({named} named), filled at start-up{entry} (static contents are placeholders)"
    )


def _set_module_comment(block: int, unit: Unit, fields: list[ModuleField]) -> None:
    """Replace WP1.2's generic block summary (or our older text); keep any user comment."""
    old = ida_bytes.get_cmt(block, True) or ""
    if old and not old.startswith(objects.COMMENT_PREFIX):
        return  # the user's
    text = module_comment(unit, fields)
    if old != text:
        ida_bytes.set_cmt(block, text, True)


def name_unit(
    unit: Unit,
    profile: Profile,
    report: ApplyReport | None = None,
    model: ProgramModel | None = None,
    finish: bool = True,
) -> list[ModuleField]:
    """Analyse + apply one unit and record the result. Errors go to the report (C8).

    ``finish``: also decide the functor argument types from every recorded application site
    (a batch run passes ``False`` and calls :func:`finish_functor_args` once at the end)."""
    report = report if report is not None else ApplyReport()
    if model is None:
        try:
            model = get_program_model()  # foreign unit scopes, struct names of the other units
        except CamleonAnalysisError:
            model = None
    doc = _load_doc()
    prev_rec = doc["units"].get(unit.name)
    # names WE generated last time (a recorded user rename is not "ours")
    previous = (
        [f[1] if f[2] != modblock.S_USER else None for f in prev_rec["fields"]]
        if prev_rec
        else None
    )
    tname = modblock.type_name(unit.name)
    try:
        keep = _user_renames(unit.name, tname, previous)
        res = analyze_unit_full(unit, profile, keep, model)
    except CamleonAnalysisError as exc:
        report.add_failure(None, f"{unit.name}: {exc}")
        return []
    if res is None:
        report.add_skip("unit without module block")
        return []
    block, fields = res.block, res.fields
    if not fields:
        report.add_skip("empty module block")
        return []
    forest = res.subs.forest
    slots: dict[int, str] = {}
    done: dict[str, list[str]] = {}
    if forest.modules:
        try:
            slots, done = submod.apply_forest(
                unit, forest, (prev_rec or {}).get("subs"), report,
                _declare, _mark, _is_ours, _user_renames,
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - sub-modules are optional (C4)
            log.warn(f"{unit.name}: sub-module structs failed: {type(exc).__name__}: {exc}")
            slots, done = {}, {}
    applied = apply_module_fields(unit, block, fields, report, slots or None)
    if applied and forest.by_ea and done:
        submod.type_static_blocks(forest, done, _may_retype, report)
    rec = {
        "block": block,
        "type": tname,
        "applied": applied,
        "fields": [[f.index, f.name, f.source, f.kind, f.value] for f in fields],
    }
    if done:
        rec["subs"] = submod.store_record(forest, done, res.subs)
    if res.subs.apps:
        rec["apps"] = submod.app_records(
            unit.name, res.subs.apps, forest, [f.name for f in fields],
            [f.recovered for f in fields], profile.symbol_sep,
        )  # fmt: skip
    doc["units"][unit.name] = rec
    _save_doc(doc)
    if finish:
        finish_functor_args(profile, report, model)
    named = sum(1 for f in fields if f.recovered)
    log.debug(f"{unit.name}: {named}/{len(fields)} module fields named")
    return fields


FUNCTOR_COMMENT = "[Camleon modules] "


def _functor_comment(rec: dict, params: list[dict]) -> str:
    """Repeatable comment of a functor body: the struct of each argument module, or why none."""
    lines = []
    for p in params:
        dec = p["decision"]
        if dec is None:
            continue
        sites = ", ".join(dec["sites"]) or "?"
        if p["type"]:
            members = ", ".join(dec["names"])
            lines.append(f"parameter {p['param']}: struct {p['type']} {{ {members} }}  (applied to {sites})")
        elif not dec["agree"]:
            lines.append(
                f"parameter {p['param']}: not typed, application sites disagree "
                f"({dec['reason']}); candidates: {sites}"
            )
    unk = sum(p["unknown_sites"] for p in params)
    if unk:
        lines.append(f"{unk} application site(s) with an unknown argument shape were not used")
    if rec.get("unseen"):
        lines.append(
            f"{rec['unseen']} other call(s) of this functor (outside the unit entries, e.g. an "
            f"application of an unpacked first-class module) were not analysed"
        )
    head = f"{FUNCTOR_COMMENT}functor {rec['display']}"
    return head + ("\n" + "\n".join(lines) if lines else "")


def _set_functor_comment(target: int, text: str) -> None:
    func = ida_funcs.get_func(target)
    if func is None:
        return
    old = ida_funcs.get_func_cmt(func, True) or ""
    if old and not old.startswith(FUNCTOR_COMMENT):
        return  # the user's
    if old != text:
        ida_funcs.set_func_cmt(func, text, True)


def _declare_arg_struct(
    cand: str, names: list[str], prev_names: list[str] | None, label: str, report: ApplyReport,
    unit: str, target: int,
) -> list[str] | None:  # fmt: skip
    """Declare one functor-argument struct (ownership rules of the module structs)."""
    if types.type_exists(cand) and not _is_ours(cand):
        report.add_skip(f"{cand}: struct exists and is not Camleon's")
        return None
    keep = _user_renames(unit, cand, prev_names)
    fields = [
        ModuleField(i, keep.get(i, n), modblock.S_USER if i in keep else modblock.S_FALLBACK, modblock.K_UNKNOWN)
        for i, n in enumerate(names)
    ]  # fmt: skip
    declared = _declare(cand, fields)
    if declared is None:
        report.add_failure(target, f"declare {cand}")
        return None
    _mark(cand, label)
    return [f.name for f in declared]


def _call_count(target: int) -> int:
    """Number of direct calls (and tail jumps) of the function at ``target`` in the IDB."""
    n = 0
    for ref in idautils.CodeRefsTo(target, False):
        if ida_funcs.get_func(ref) is not None:
            n += 1
    return n


def finish_functor_args(
    profile: Profile, report: ApplyReport | None = None, model: ProgramModel | None = None
) -> None:
    """Type the argument module of every functor whose application sites agree (Phase 2 / S4).

    Reads the sites recorded by :func:`name_unit` for all units, decides each parameter with
    :func:`src.core.submod.decide_arg`, declares ``OCamlModule_<Unit>__<Functor>__arg<p>`` (same
    ownership rules as the other module structs) and records ``doc["functors"]``. A functor
    whose sites disagree keeps untyped parameters and gets a comment listing the candidates.
    """
    from src.core import submod as core_sub
    from src.core.mangling import parse_symbol

    report = report if report is not None else ApplyReport()
    doc = _load_doc()
    units_apps = {u: rec["apps"] for u, rec in doc["units"].items() if rec.get("apps")}
    decisions = submod.decide_functors(units_apps)
    previous = doc.get("functors") or {}
    new: dict[str, dict] = {}
    table: dict[int, list[str | None]] = {}
    taken: dict[str, int] = {}  # arg struct name -> functor code (two functors may share a name)
    reserved = submod.unit_type_names(model)
    for target, d in decisions.items():
        sym = parse_symbol(d["callee"], prefer_sep=profile.symbol_sep)
        unit = sym.unit or ""
        fname = d["display"].rsplit(".", 1)[-1]
        prev_params = (previous.get(str(target)) or {}).get("params") or []
        params: list[dict] = []
        for p in d["params"]:
            dec = p["decision"]
            tname: str | None = None
            if dec is not None and dec["agree"] and unit and dec["names"]:
                cand = core_sub.arg_type_name(unit, fname, p["param"], reserved)
                while cand in taken and taken[cand] != target:  # two functors of one name
                    cand += "_"
                taken[cand] = target
                prev = prev_params[p["param"]] if p["param"] < len(prev_params) else {}
                prev_names = ((prev or {}).get("decision") or {}).get("names")
                got = _declare_arg_struct(
                    cand, dec["names"], prev_names,
                    f"argument module {p['param']} of functor {d['display']}", report, unit, target,
                )  # fmt: skip
                if got is not None:
                    tname, dec = cand, {**dec, "names": got}
            params.append({**p, "decision": dec, "type": tname})
        rec = {"callee": d["callee"], "unit": unit, "name": fname, "display": d["display"], "params": params}
        unseen = _call_count(target) - len(d["sites"])
        if unseen > 0:
            rec["unseen"] = unseen
        new[str(target)] = rec
        table[target] = [pp["type"] for pp in params]
        try:
            _set_functor_comment(target, _functor_comment(rec, params))
        except Exception as exc:  # noqa: BLE001
            log.debug(f"functor comment at {log.fmt_ea(target)}: {exc!r}")
    if new != previous:
        doc["functors"] = new
        _save_doc(doc)
    submod.set_functor_types(table)


def name_module_fields(
    model: ProgramModel, profile: Profile | None = None, include_stdlib: bool = False
) -> ApplyReport:
    """Name the module fields of every (non-stdlib) unit; merged report."""
    profile = profile or detect_idb_profile()
    abi.require_supported(profile)
    units = [u for u in model.units if not u.is_startup and (include_stdlib or not u.is_stdlib)]
    total = ApplyReport()
    named = fields_total = 0
    with doc_session():
        for i, u in enumerate(units):
            if ida_kernwin.user_cancelled():
                log.warn("module field naming cancelled")
                break
            ida_kernwin.replace_wait_box(
                f"Camleon: module fields {u.name} ({i + 1}/{len(units)})"
            )
            try:
                fields = name_unit(u, profile, total, model, finish=False)
            except Exception as exc:  # noqa: BLE001 - one bad unit must not abort the run
                total.add_failure(None, f"{u.name}: {type(exc).__name__}: {exc}")
                continue
            named += sum(1 for f in fields if f.recovered)
            fields_total += len(fields)
    try:
        finish_functor_args(profile, total, model)
    except Exception as exc:  # noqa: BLE001 - optional (C4)
        log.warn(f"functor arguments: {type(exc).__name__}: {exc}")
    log.info(
        f"module fields ({len(units)} units): {named}/{fields_total} fields named; "
        f"{total.summary()}"
    )
    return total


# --------------------------------------------------------------------------- actions


def _run(include_stdlib: bool) -> None:
    profile = prepare_profile()
    if profile is None:
        return
    try:
        model = get_program_model()
    except CamleonAnalysisError as exc:
        log.error(f"program model: {exc}")
        return
    ida_kernwin.show_wait_box("Camleon: naming module fields...")
    try:
        name_module_fields(model, profile, include_stdlib)
    finally:
        ida_kernwin.hide_wait_box()


def name_module_fields_all() -> None:
    """Action: name the module block fields of every user unit."""
    _run(include_stdlib=False)


def name_module_fields_all_with_stdlib() -> None:
    """Action: same, including Stdlib/Camlinternal*/Std_exit."""
    _run(include_stdlib=True)

