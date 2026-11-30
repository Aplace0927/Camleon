"""Sub-modules, functor results and functor arguments as module structs (Phase 2 / S4).

IDA side of :mod:`src.core.submod` / :mod:`src.core.functor`. Called from
:mod:`src.modules.modblock` while a unit's module block is analysed:

* :func:`analyze` reads the frametable scopes of the unit (``-g`` builds), analyses the functors
  the entry applies (the callee body is replayed), and returns a :class:`~src.core.submod.Forest`
  plus the extra name hints for the unit's own fields;
* :func:`apply_forest` declares one ``OCamlModule_<Unit>__<Path>`` struct per sub-module (children
  first), types the static (flambda) blocks, and returns ``slot -> struct name`` so the unit's
  struct declares those members as pointers (``OCamlModule_<Unit>__Outer *Outer``).

Ownership (C5/C6): a struct is only (re)declared when Camleon made it (type comment starting with
:data:`~src.modules.modblock.MARKER`); a member that is neither ``field_<i>`` nor the name we
generated last time is a user rename and is kept; a user type on a static block is never replaced.
Never raises into the caller (C4): :func:`analyze` returns an empty result on any error.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ida_bytes
import ida_funcs
import ida_idaapi
import ida_loader
import ida_name
import ida_nalt

from src.core import abi
from src.core import frametable as ft
from src.core import functor as fn
from src.core import modblock as cm
from src.core import submod as sm
from src.core.frametable import FrameDescr
from src.core.insn import Insn
from src.core.mangling import SymKind, parse_symbol
from src.core.modblock import EntryTrace, Hint, ModuleField, ValueInfo
from src.core.program import ProgramModel, Unit
from src.core.report import ApplyReport
from src.ida import log, types
from src.ida.insn import decode_with_names
from src.ida.reader import IdaReader

# --------------------------------------------------------------------------- caches

_db: tuple[str, str] | None = None
_descrs: dict[str, dict[int, FrameDescr]] = {}
_shapes: dict[int, tuple[fn.FunctorShape | None, str]] = {}


def forget() -> None:
    """Drop the per-database caches (frametables, analysed functors)."""
    global _db
    _db = None
    _descrs.clear()
    _shapes.clear()


def _check_db() -> None:
    global _db
    key = (ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "", ida_nalt.retrieve_input_file_md5().hex())
    if key != _db:
        _descrs.clear()
        _shapes.clear()
        _db = key


# --------------------------------------------------------------------------- scopes


def unit_descrs(unit: Unit, profile: abi.Profile, reader: IdaReader) -> dict[int, FrameDescr]:
    """Frame descriptors of ``unit`` by return address (empty without a frametable)."""
    _check_db()
    if unit.name in _descrs:
        return _descrs[unit.name]
    out: dict[int, FrameDescr] = {}
    if unit.frametable:
        try:
            res = ft.parse_frametable_ex(reader, unit.frametable, profile)
            out = {d.retaddr: d for d in res.descrs}
        except Exception as exc:  # noqa: BLE001 - scopes are an optional evidence source
            log.debug(f"{unit.name}: frametable for scopes: {exc!r}")
    _descrs[unit.name] = out
    return out


def _defname(chain) -> str | None:  # noqa: ANN001
    """Defname of the function a descriptor belongs to (outermost entry of an inlining chain)."""
    return chain[-1].defname if chain else None


def _alloc_scope(d: FrameDescr, unit: str) -> tuple[str, ...] | None:
    chains = [c for c in (d.alloc_debuginfo or ()) if c]
    if not chains:
        return sm.split_defname(_defname(d.debuginfo), unit)
    paths = {sm.split_defname(_defname(c), unit) for c in chains}
    return paths.pop() if len(paths) == 1 else None


def build_scopes(
    unit: Unit, insns: list[Insn], descrs: dict[int, FrameDescr], sep: str | None
) -> sm.Scopes:
    """Scope evidence of ``unit``: allocation/call scopes in the entry, module path per function."""
    alloc: dict[int, tuple[str, ...]] = {}
    call: dict[int, tuple[str, ...]] = {}
    func: dict[int, tuple[str, ...]] = {}
    for ins in insns:
        if ins.mnem != "call":
            continue
        d = descrs.get(ins.end)
        if d is None:
            continue
        if d.is_alloc:
            p = _alloc_scope(d, unit.name)
            if p is not None:
                alloc[ins.ea] = p
        else:
            p = sm.split_defname(_defname(d.debuginfo), unit.name)
            if p is not None:
                call[ins.ea] = p
    for d in descrs.values():
        if not d.debuginfo:
            continue
        f = ida_funcs.get_func(d.retaddr - 1)
        if f is None or f.start_ea in func:
            continue
        sym = parse_symbol(ida_name.get_name(f.start_ea) or "", prefer_sep=sep)
        if sym.kind is not SymKind.FUNCTION or not sym.name:
            continue
        p = sm.function_module_path(_defname(d.debuginfo), unit.name, sym.name)
        if p is not None:
            func[f.start_ea] = p
    return sm.Scopes(alloc, call, func)


# --------------------------------------------------------------------------- functors


@dataclass(frozen=True, slots=True)
class FunctorApp:
    """A functor application seen in a unit's entry (what the init view prints)."""

    slot: int
    callee: str  # raw symbol of the functor
    display: str  # ``Set.Make`` / ``Make``
    call_ea: int
    target: int  # the functor's code
    arity: int  # number of argument modules
    args: tuple[cm.Word, ...] = ()  # the argument registers at the call (rax, rbx, ...)


def _functor_scope_name(target: int, model: ProgramModel | None, sep: str | None,
                        profile: abi.Profile, reader: IdaReader) -> str:
    """The functor's own binding name from the scope of its first frame (``Make``), else ``""``."""
    if model is None:
        return ""
    f = ida_funcs.get_func(target)
    if f is None:
        return ""
    sym = parse_symbol(ida_name.get_name(f.start_ea) or "", prefer_sep=sep)
    unit = next((u for u in model.units if u.name == sym.unit), None) if sym.unit else None
    if unit is None:
        return ""
    descrs = unit_descrs(unit, profile, reader)
    for ra in sorted(a for a in descrs if f.start_ea < a <= f.end_ea):
        p = sm.split_defname(_defname(descrs[ra].debuginfo), unit.name)
        if p and len(p) == 1:
            return p[0]
    return ""


def _functor_name_from_closures(
    shape: fn.FunctorShape, unit_name: str, model: ProgramModel | None, profile: abi.Profile,
    reader: IdaReader, sep: str | None,
) -> str:  # fmt: skip
    """``Make`` from the scopes of the closures a functor result holds (``Unit.Make.add``)."""
    unit = next((u for u in (model.units if model else []) if u.name == unit_name), None)
    if unit is None:
        return ""
    descrs = unit_descrs(unit, profile, reader)
    codes = {w.code for w in shape.words if w.kind == fn.W_CLOSURE and w.code}
    votes: dict[str, int] = {}
    for ra, d in descrs.items():
        if not d.debuginfo:
            continue
        f = ida_funcs.get_func(ra - 1)
        if f is None or f.start_ea not in codes:
            continue
        sym = parse_symbol(ida_name.get_name(f.start_ea) or "", prefer_sep=sep)
        p = sm.function_module_path(_defname(d.debuginfo), unit.name, sym.name or "")
        if p and len(p) == 1:
            votes[p[0]] = votes.get(p[0], 0) + 1
    return max(votes, key=lambda k: votes[k]) if votes else ""


def functor_shape(
    target: int, callee: str, model: ProgramModel | None, sep: str | None,
    profile: abi.Profile, reader: IdaReader, _depth: int = 0,
) -> tuple[fn.FunctorShape | None, str]:  # fmt: skip
    """``(shape, display name)`` of the functor at ``target``; ``(None, "")`` if it is not one.

    A function counts as a functor when it returns a freshly allocated block holding closures
    (or words copied from another functor's result: a signature coercion wrapper such as
    ``Stdlib.Set.fun_NNNN`` around ``Make_NNNN``) *and* its binding name (or, for anonymous
    ``fun_N``, the scope of its first frame, or the wrapped functor's name) is capitalised.
    """
    _check_db()
    if target in _shapes:
        return _shapes[target]
    res: tuple[fn.FunctorShape | None, str] = (None, "")
    _shapes[target] = res  # recursion guard
    try:
        f = ida_funcs.get_func(target)
        if f is not None and f.start_ea == target and _depth < 3:
            sym = parse_symbol(callee, prefer_sep=sep)
            binding = sym.name if sym.kind is SymKind.FUNCTION else None
            name = binding if binding and binding[0].isupper() else ""
            if not name and binding not in (None, "fun"):
                _shapes[target] = res
                return res  # an ordinary lower-case function is never a functor
            insns, names = decode_with_names(target)
            shape = fn.analyze_functor(insns, names, reader)
            if shape is not None:
                shape, inner_name = _resolve_copies(shape, model, sep, profile, reader, _depth)
                if not name:
                    name = _functor_scope_name(target, model, sep, profile, reader) or inner_name
                if not name and sym.unit:
                    name = _functor_name_from_closures(shape, sym.unit, model, profile, reader, sep)
                if name and name[0].isupper():
                    res = (shape, name)
    except Exception as exc:  # noqa: BLE001
        log.debug(f"functor {callee}: {exc!r}")
    _shapes[target] = res
    return res


def _resolve_copies(
    shape: fn.FunctorShape, model: ProgramModel | None, sep: str | None,
    profile: abi.Profile, reader: IdaReader, depth: int,
) -> tuple[fn.FunctorShape, str]:  # fmt: skip
    """Replace the words copied from another functor's result by that result's words."""
    if not any(w.kind == fn.W_COPY for w in shape.words):
        return shape, ""
    inner: dict[int, tuple[fn.FunctorShape | None, str]] = {}
    inner_name = ""
    words: list[fn.FunctorWord] = []
    for w in shape.words:
        if w.kind != fn.W_COPY or w.code is None or w.imm is None:
            words.append(w)
            continue
        if w.code not in inner:
            raw = ida_name.get_name(w.code) or ""
            inner[w.code] = functor_shape(w.code, raw, model, sep, profile, reader, depth + 1)
        sub, nm = inner[w.code]
        inner_name = inner_name or nm
        words.append(sub.words[w.imm] if sub is not None and w.imm < len(sub.words) else fn.FunctorWord(fn.W_UNKNOWN))
    return fn.FunctorShape(tuple(words), shape.tag, shape.ret_ea, shape.alloc_ea), inner_name


def pretty_unit(unit: str) -> str:
    """``Stdlib__Set`` -> ``Set``; user units unchanged."""
    return unit.removeprefix("Stdlib__")


def functor_display(callee: str, name: str, sep: str | None, own_unit: str = "") -> str:
    """``Set.Make`` for ``camlStdlib__Set.fun_3025``, ``Make`` for a functor of the unit itself."""
    sym = parse_symbol(callee, prefer_sep=sep)
    if not sym.unit or sym.unit == own_unit:
        return name
    return f"{pretty_unit(sym.unit)}.{name}"


# --------------------------------------------------------------------------- analysis


@dataclass(slots=True)
class UnitSubs:
    """Result of :func:`analyze` for one unit."""

    forest: sm.Forest = field(default_factory=sm.Forest)
    hints: list[Hint] = field(default_factory=list)  # extra name evidence for the unit's fields
    apps: dict[int, FunctorApp] = field(default_factory=dict)  # slot -> functor application


def _functor_binding_names(infos: dict[int, ValueInfo], sep: str | None, unit: str) -> frozenset[str]:
    out: set[str] = set()
    for info in infos.values():
        for h in info.hints:
            if h.kind == "symbol":
                n = cm.binding_name_from_symbol(h.text, unit, prefer_sep=sep)
                if n and n[0].isupper():
                    out.add(n)
    return frozenset(out)


def _unit_type_names(model: ProgramModel | None) -> frozenset[str]:
    """``OCamlModule_<Unit>`` of every unit: sub-module structs may never take these names."""
    if model is None:
        return frozenset()
    return frozenset(cm.type_name(u.name) for u in model.units)


def _needs_analysis(infos: dict[int, ValueInfo]) -> bool:
    for i, v in infos.items():
        if v.origin == "alloc" and v.words and any(w.kind == "fld" and w.a > i for w in v.words):
            return True
        if v.origin == "call" or (v.origin == "static" and v.kind == cm.K_BLOCK and v.tag == 0):
            return True
    return False


def analyze(
    unit: Unit,
    profile: abi.Profile,
    reader: IdaReader,
    nfields: int,
    infos: dict[int, ValueInfo],
    trace: EntryTrace,
    insns: list[Insn],
    names: dict[int, str],
    model: ProgramModel | None = None,
) -> UnitSubs:
    """Forest + hints of ``unit``; an empty result when nothing applies or on any error."""
    out = UnitSubs()
    if not _needs_analysis(infos):
        return out
    try:
        sep = profile.symbol_sep
        descrs = unit_descrs(unit, profile, reader) if unit.entry is not None else {}
        scopes = build_scopes(unit, insns, descrs, sep) if descrs else sm.Scopes()
        call_targets = {c.ea: c.target for c in trace.calls if c.target is not None}
        shapes: dict[int, fn.FunctorShape] = {}
        fnames: dict[int, tuple[str, str]] = {}  # call ea -> (callee, display)
        for slot, info in infos.items():
            if info.origin != "call" or info.origin_ea is None or not info.callee:
                continue
            target = call_targets.get(info.origin_ea)
            if target is None:
                continue
            shape, name = functor_shape(target, info.callee, model, sep, profile, reader)
            if shape is not None:
                shapes[info.origin_ea] = shape
                fnames[info.origin_ea] = (info.callee, functor_display(info.callee, name, sep, unit.name))
        forest = sm.build_forest(
            unit.name, nfields, infos, reader, names, scopes=scopes, prefer_sep=sep,
            functors=shapes, call_targets=call_targets,
            functor_names=_functor_binding_names(infos, sep, unit.name),
            reserved=_unit_type_names(model),
        )  # fmt: skip
        out.forest = forest
        for slot, hs in forest.slot_hints.items():
            out.hints.extend(hs)
        # functor applications whose result could not be typed still get their binding name
        for slot, info in infos.items():
            if info.origin == "call" and info.origin_ea in scopes.call and info.callee:
                sym = parse_symbol(info.callee, prefer_sep=sep)
                if (sym.name and sym.name[0].isupper()) or info.origin_ea in shapes:
                    p = scopes.call[info.origin_ea]
                    if p and slot not in forest.slot_hints:
                        out.hints.append(Hint(slot, sm.H_SCOPE, p[-1]))
        arity_of = {
            i.code: abs(i.arity or 1) for i in infos.values() if i.kind == cm.K_CLOSURE and i.code
        }
        for slot, info in infos.items():
            if info.origin == "call" and info.origin_ea in shapes:
                callee, display = fnames[info.origin_ea]
                target = call_targets[info.origin_ea]
                arity = max(1, min(arity_of.get(target, 1), len(info.args)))
                out.apps[slot] = FunctorApp(
                    slot, callee, display, info.origin_ea, target, arity, info.args[:arity]
                )
    except Exception as exc:  # noqa: BLE001 - contract C4/C8: log and carry on without S4
        log.warn(f"{unit.name}: sub-module analysis failed: {type(exc).__name__}: {exc}")
        return UnitSubs()
    return out


# --------------------------------------------------------------------------- application

MARKER = "Camleon module block"  # same prefix as modblock.MARKER (one ownership test)


def _generated(prev: dict | None, tname: str) -> list[str] | None:
    rec = (prev or {}).get(tname)
    return list(rec["names"]) if rec else None


def apply_forest(
    unit: Unit,
    forest: sm.Forest,
    previous: dict | None,
    report: ApplyReport,
    declare,  # noqa: ANN001  modblock._declare
    mark,  # noqa: ANN001  modblock._mark
    is_ours,  # noqa: ANN001  modblock._is_ours
    user_renames,  # noqa: ANN001  modblock._user_renames
) -> tuple[dict[int, str], dict[str, list[str]]]:
    """Declare the sub-module structs. Returns ``(slot -> struct name, struct -> member names)``.

    Only structs that were declared are returned, so a failed declaration leaves the parent
    member a plain ``value``.
    """
    done: dict[str, list[str]] = {}
    for m in forest.modules:
        tname = m.type_name
        if types.type_exists(tname) and not is_ours(tname):
            report.add_skip(f"{tname}: struct exists and is not Camleon's")
            log.warn(f"{tname} exists and was not created by Camleon: left alone")
            continue
        prev_names = _generated(previous, tname)
        keep = user_renames(unit.name, tname, prev_names)
        fields = [
            ModuleField(
                f.index, keep.get(f.index, f.name), cm.S_USER if f.index in keep else f.source,
                f.kind, f.value,
            )
            for f in m.fields
        ]  # fmt: skip
        ptr = {f.index: f.child for f in m.fields if f.child and f.child in done}
        declared = declare(tname, fields, ptr)
        if declared is None:
            report.add_failure(m.ea, f"declare {tname}")
            continue
        mark(tname, _comment(m))
        done[tname] = [f.name for f in declared]
    slots = {s: t for s, t in forest.slot_types.items() if t in done}
    return slots, done


def _comment(m: sm.SubModule) -> str:
    where = {"alloc": "built by the unit entry", "static": "static block", "functor": "functor result"}
    extra = f" of {m.functor}" if m.origin == "functor" and m.functor else ""
    return f"sub-module {'.'.join(m.path)} ({where.get(m.origin, m.origin)}{extra}); pointer to the block"


# --------------------------------------------------------------------------- functor arguments


def _member_at(ea: int) -> str | None:
    """Name of the struct member at the global address ``ea`` (``None`` if untyped / generic)."""
    import ida_typeinf

    head = ida_bytes.get_item_head(ea)
    tif = ida_typeinf.tinfo_t()
    udt = ida_typeinf.udt_type_data_t()
    if head == ida_idaapi.BADADDR or not ida_nalt.get_tinfo(tif, head) or not tif.get_udt_details(udt):
        return None
    for m in udt:
        if m.offset == (ea - head) * 8 and m.name and not m.name.startswith(cm.FALLBACK_PREFIX):
            return m.name
    return None


def _global_unit(addrs: list[int], sep: str | None) -> str:
    """Unit whose module block holds every address in ``addrs`` (``Int`` for ``camlStdlib__Int``)."""
    units = set()
    for a in addrs:
        sym = parse_symbol("", prefer_sep=sep)
        for back in range(0, 8192, abi.WORD_SIZE):  # the module block's own label, before ``a``
            n = ida_name.get_name(a - back) or ""
            if n.startswith("caml") and "." not in n:
                sym = parse_symbol(n, prefer_sep=sep)
                break
        units.add(sym.unit or "")
    return pretty_unit(units.pop()) if len(units) == 1 and "" not in units else ""


def arg_descs(
    app: FunctorApp,
    forest: sm.Forest,
    field_names: list[str],
    recovered: list[bool],
    sep: str | None,
) -> list[tuple[str, list[str | None] | None]]:
    """``(label, member names)`` of each argument module of ``app`` (``None`` names: unknown shape)."""

    def slot_name(i: int) -> str | None:
        return field_names[i] if 0 <= i < len(field_names) and recovered[i] else None

    def word_name(w: cm.Word) -> str | None:
        if w.kind == "fld":
            return slot_name(w.a)
        if w.kind == "ldg":
            return _member_at(w.a)
        return None

    out: list[tuple[str, list[str | None] | None]] = []
    for w in app.args:
        if w.kind == "fld" and 0 <= w.a < len(field_names):
            mod = forest.by_slot.get(w.a)
            label = field_names[w.a]
            out.append((label, [f.name if f.recovered else None for f in mod.fields] if mod else None))
        elif w.kind == "blk" and w.words:
            label = _global_unit([x.a for x in w.words if x.kind == "ldg"], sep) if all(
                x.kind == "ldg" for x in w.words
            ) else ""
            out.append((label or "<module>", [word_name(x) for x in w.words]))
        elif w.kind == "addr":
            mod = forest.by_ea.get(w.a)
            out.append((mod.name if mod and mod.named else "<module>",
                        [f.name if f.recovered else None for f in mod.fields] if mod else None))  # fmt: skip
        else:
            out.append(("?", None))
    return out


def app_records(
    unit: str, apps: dict[int, FunctorApp], forest: sm.Forest, field_names: list[str],
    recovered: list[bool], sep: str | None,
) -> list[dict]:  # fmt: skip
    """Json records of the functor applications of one unit (store ``modblock``/``apps``)."""
    out = []
    for slot, app in sorted(apps.items()):
        try:
            descs = arg_descs(app, forest, field_names, recovered, sep)
        except Exception as exc:  # noqa: BLE001
            log.debug(f"{unit}: argument description failed: {exc!r}")
            descs = [("?", None)] * app.arity
        out.append({
            "slot": slot, "callee": app.callee, "target": app.target, "display": app.display,
            "call": app.call_ea, "args": [[lab, names] for lab, names in descs],
        })  # fmt: skip
    return out


def decide_functors(units_apps: dict[str, list[dict]]) -> dict[int, dict]:
    """Group the application sites of every unit by functor and decide each parameter.

    Returns ``target -> {"callee", "display", "unit", "name", "params": [ArgDecision-as-dict]}``.
    Pure data in, pure data out (the caller declares the structs).
    """
    by_target: dict[int, list[tuple[str, dict]]] = {}
    for uname, apps in units_apps.items():
        for a in apps:
            by_target.setdefault(a["target"], []).append((uname, a))
    out: dict[int, dict] = {}
    for target, entries in by_target.items():
        first = entries[0][1]
        arity = len(first["args"])
        params = []
        for p in range(arity):
            sites = [
                sm.ArgSite(a["args"][p][0], tuple(a["args"][p][1]), a["call"])
                for _u, a in entries
                if p < len(a["args"]) and a["args"][p][1] is not None
            ]
            unknown = sum(1 for _u, a in entries if p >= len(a["args"]) or a["args"][p][1] is None)
            d = sm.decide_arg(p, sites)
            params.append({
                "param": p,
                "decision": None if d is None else {
                    "agree": d.agree, "names": list(d.names), "sites": list(d.sites), "reason": d.reason,
                },
                "unknown_sites": unknown,
            })  # fmt: skip
        out[target] = {
            "callee": first["callee"], "display": first["display"], "params": params,
            "sites": [a["call"] for _u, a in entries],
        }  # fmt: skip
    return out


_ftypes: dict[int, list[str | None]] | None = None
_ftypes_db: tuple[str, str] | None = None


def set_functor_types(table: dict[int, list[str | None]]) -> None:
    """Replace the in-memory ``functor code -> struct per parameter`` table (after a run)."""
    global _ftypes, _ftypes_db
    _check_db()
    _ftypes, _ftypes_db = dict(table), _db


def functor_arg_types(code_ea: int) -> list[str | None] | None:
    """Struct of every parameter of the functor whose code is ``code_ea`` (``None`` entries: the
    application sites disagree or were not seen). Read from the store once per database."""
    global _ftypes, _ftypes_db
    _check_db()
    if _ftypes is None or _ftypes_db != _db:
        from src.modules.program import load_store

        doc = load_store().get("modblock")
        table: dict[int, list[str | None]] = {}
        for k, rec in ((doc or {}).get("functors") or {}).items():
            table[int(k)] = [p.get("type") for p in rec.get("params", [])]
        _ftypes, _ftypes_db = table, _db
    return _ftypes.get(code_ea)


def functor_arg_type(code_ea: int, param: int) -> str | None:
    """Struct of parameter ``param`` of the functor at ``code_ea`` (``None``: unknown/disagreeing)."""
    row = functor_arg_types(code_ea)
    return row[param] if row is not None and 0 <= param < len(row) else None


def store_record(forest: sm.Forest, done: dict[str, list[str]], subs: UnitSubs) -> dict:
    """Json record of the declared sub-modules (store key ``modblock``, unit field ``subs``):
    ``{struct: {"names": [...], "origin", "slot", "ea", "path", "fields": [[i, name, source,
    kind, child]], "functor"}}`` plus the functor applications under ``"~apps"``."""
    out: dict = {}
    for m in forest.modules:
        if m.type_name not in done:
            continue
        out[m.type_name] = {
            "names": done[m.type_name],
            "origin": m.origin,
            "slot": m.slot,
            "ea": m.ea,
            "path": list(m.path),
            "functor": m.functor,
            "fields": [[f.index, n, f.source, f.kind, f.child] for f, n in zip(m.fields, done[m.type_name], strict=False)],
        }
    return out


def type_static_blocks(
    forest: sm.Forest, done: dict[str, list[str]], may_retype, report: ApplyReport  # noqa: ANN001
) -> int:
    """Type the static (flambda) sub-module blocks themselves; returns how many were typed."""
    n = 0
    for ea, m in forest.by_ea.items():
        if m.type_name not in done:
            continue
        try:
            if not may_retype(ea, m.type_name):
                continue
            if types.apply_named_type(ea, m.type_name):
                n += 1
                if ida_bytes.get_cmt(ea, True) is None:
                    ida_bytes.set_cmt(ea, f"OCaml module block {'.'.join(m.path)}: {len(m.fields)} fields", True)
        except Exception as exc:  # noqa: BLE001
            report.add_failure(ea, f"type {m.type_name}: {exc!r}")
    return n


def unit_type_names(model: ProgramModel | None) -> frozenset[str]:
    return _unit_type_names(model)


__all__ = [
    "FunctorApp", "UnitSubs", "analyze", "apply_forest", "build_scopes", "forget",
    "app_records", "decide_functors", "functor_arg_type", "functor_arg_types", "functor_display", "pretty_unit",
    "set_functor_types", "type_static_blocks", "unit_descrs",
]  # fmt: skip

