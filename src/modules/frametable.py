"""Frametables on the IDA side: index, queries and call-site annotations (WP4.5).

Analysis: ``parse_units`` reads the per-unit ``camlX.frametable`` tables of the program model
through ``src.core.frametable`` (no IDB mutation). The result is persisted compactly in the shared
netnode store (contract C9) under the top-level key ``"frametable"``::

    {"version": 1, "stamp": <ns>, "legacy": false, "scope": "user"|"all", "strs": [...],
     "units": {"S02_closures": {"ft": <ea>, "n": <declared>, "err": <errors>,
                                "d": [[retaddr, frame_data, [live u16...], [wosize...]|null,
                                       chain|0, [chain|0 per alloc]?], ...]}}}

``chain`` = ``[[file_i, line, end_line, start_char, end_char, defname_i, raise], ...]`` with
indices into ``strs`` (-1 = no defname). Queries (``descr_at``, ``live_roots_at``,
``source_location``, ``function_slots``) load the index lazily and never write.

Apply: ``annotate_units`` writes ONE regular comment per call site (the instruction before the
return address) starting with ``COMMENT_PREFIX``. Only comments with that prefix are replaced, so
user comments and the ``[Camleon] `` comments of other features are never touched and a rerun
changes nothing. Return addresses outside any function (missed code on stripped binaries) are
reported; before annotating, ``code_repair.repair_tables`` (Phase 2 / N12) makes code of the bytes
around the return addresses IDA left as data and lets a function own them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import ida_bytes
import ida_funcs
import ida_idaapi
import ida_kernwin
import ida_loader
import idaapi

from src.core import abi
from src.core import frametable as ft
from src.core.errors import CamleonAnalysisError
from src.core.frametable import DebugInfo, FrameDescr, FrameIndex, Root, RootKind
from src.core.program import ProgramModel, Unit
from src.core.report import ApplyReport
from src.ida import log
from src.ida.reader import IdaReader
from src.modules.program import get_program_model, load_store, save_store
from src.modules.symbol import detect_idb_profile

STORE_KEY = "frametable"
STORE_VERSION = 1
# Not "[Camleon] ": runtime_patterns replaces comments with that prefix, so a different marker
# keeps the two annotators from overwriting each other.
COMMENT_PREFIX = "[Camleon:GC] "


# --------------------------------------------------------------------------- analysis


@dataclass(slots=True)
class UnitTable:
    """Parsed frametable of one unit."""

    unit: str
    table_ea: int
    declared: int
    descrs: list[FrameDescr]
    errors: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ParsedProgram:
    tables: list[UnitTable]
    legacy_debuginfo: bool
    scope: str  # "user" | "all"

    def index(self) -> FrameIndex:
        return FrameIndex(d for t in self.tables for d in t.descrs)

    @property
    def errors(self) -> int:
        return sum(len(t.errors) for t in self.tables)


def selected_units(model: ProgramModel, include_stdlib: bool) -> list[Unit]:
    """Units with a frametable: user units, plus Stdlib/Camlinternal*/Std_exit/startup if asked."""
    return [u for u in model.units if u.frametable and (include_stdlib or not u.is_stdlib)]


def parse_units(
    model: ProgramModel,
    include_stdlib: bool = False,
    profile: abi.Profile | None = None,
    reader: IdaReader | None = None,
) -> ParsedProgram:
    """Parse the frametable of every selected unit (no IDB mutation, never raises)."""
    reader = reader or IdaReader()
    profile = profile or detect_idb_profile()
    # The 5.0/5.1 vs 5.2+ debuginfo packing is decided once for the whole program: a small unit
    # alone has too few locations for the data-based guess (the Profile alone cannot tell 5.1
    # from 5.2: same symbol scheme). Stdlib tables are always sampled, even when not applied.
    all_tables = [u.frametable for u in model.units if u.frametable]
    guess = ft.guess_legacy_debuginfo(reader, all_tables)
    legacy = ft.debuginfo_is_legacy(profile) if guess is None else guess
    out = ParsedProgram([], legacy, "all" if include_stdlib else "user")
    for u in selected_units(model, include_stdlib):
        assert u.frametable is not None
        res = ft.parse_frametable_ex(
            reader, u.frametable, profile, debuginfo="legacy" if legacy else "packed"
        )
        table = UnitTable(u.name, u.frametable, res.declared, res.descrs)
        table.errors = [str(e) for e in res.errors]
        if len(res.descrs) != res.declared and not res.errors:
            table.errors.append(f"{len(res.descrs)} of {res.declared} descriptors parsed")
        out.tables.append(table)
    return out


# --------------------------------------------------------------------------- persistence


def _chain_to_json(chain: tuple[DebugInfo, ...] | None, strs: dict[str, int]) -> Any:
    if not chain:
        return 0

    def idx(s: str | None) -> int:
        if s is None:
            return -1
        return strs.setdefault(s, len(strs))

    return [
        [idx(c.file), c.line, c.end_line, c.start_char, c.end_char, idx(c.defname), int(c.is_raise)]
        for c in chain
    ]


def _chain_from_json(raw: Any, strs: list[str]) -> tuple[DebugInfo, ...] | None:
    if not raw:
        return None
    return tuple(
        DebugInfo(strs[f], line, el, sc, ec, strs[d] if d >= 0 else None, bool(r))
        for f, line, el, sc, ec, d, r in raw
    )


def to_json(parsed: ParsedProgram) -> dict[str, Any]:
    strs: dict[str, int] = {}
    units: dict[str, Any] = {}
    for t in parsed.tables:
        rows = []
        for d in t.descrs:
            row: list[Any] = [
                d.retaddr,
                abi.FRAME_RETURN_TO_C if d.return_to_c else d.frame_size | d.flags,
                [r.offset if r.kind is RootKind.STACK else (r.offset << 1) | 1 for r in d.live],
                list(d.alloc_lengths) if d.alloc_lengths is not None else None,
                _chain_to_json(d.debuginfo, strs),
            ]
            if d.alloc_debuginfo is not None:
                row.append([_chain_to_json(c, strs) for c in d.alloc_debuginfo])
            rows.append(row)
        units[t.unit] = {"ft": t.table_ea, "n": t.declared, "err": len(t.errors), "d": rows}
    return {
        "version": STORE_VERSION,
        "stamp": time.time_ns(),
        "legacy": parsed.legacy_debuginfo,
        "scope": parsed.scope,
        "strs": [s for s, _ in sorted(strs.items(), key=lambda kv: kv[1])],
        "units": units,
    }


def _descr_from_json(row: list[Any], strs: list[str]) -> FrameDescr:
    ret, fd, live, allocs, chain = row[:5]
    to_c = fd == abi.FRAME_RETURN_TO_C
    roots = tuple(
        Root(RootKind.REG, o >> 1, ft.reg_name(o >> 1)) if o & 1 else Root(RootKind.STACK, o)
        for o in live
    )
    alloc_dbg = None
    if len(row) > 5:
        alloc_dbg = tuple(_chain_from_json(c, strs) for c in row[5])
    return FrameDescr(
        retaddr=ret,
        frame_size=0 if to_c else fd & ~abi.FRAME_FLAG_MASK,
        live=roots,
        flags=0 if to_c else fd & abi.FRAME_FLAG_MASK,
        alloc_lengths=None if allocs is None else tuple(allocs),
        debuginfo=_chain_from_json(chain, strs),
        alloc_debuginfo=alloc_dbg,
        return_to_c=to_c,
    )


def save_index(parsed: ParsedProgram) -> bool:
    """Persist ``parsed``; returns ``False`` (and writes nothing) when the stored index is equal."""
    store = load_store()
    new = to_json(parsed)
    old = store.get(STORE_KEY)
    if isinstance(old, dict) and {**old, "stamp": 0} == {**new, "stamp": 0}:
        return False
    save_store({**store, STORE_KEY: new})
    _drop_cache()
    return True


def _section() -> dict[str, Any] | None:
    sec = load_store().get(STORE_KEY)
    if isinstance(sec, dict) and sec.get("version") == STORE_VERSION:
        return sec
    return None


# The index is rebuilt from the store when the database or the stored stamp changes: module state
# must not survive into the next database of the same process (idalib opens many in a row).
_cache: tuple[tuple[str, int], FrameIndex, dict[str, Any]] | None = None


def _drop_cache() -> None:
    global _cache
    _cache = None


def _idb_key() -> str:
    return ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or ""


def load_index() -> FrameIndex | None:
    """The persisted index (``None`` if never built). Cached per database and stored stamp."""
    global _cache
    sec = _section()
    if sec is None:
        return None
    key = (_idb_key(), int(sec.get("stamp", 0)))
    if _cache is not None and _cache[0] == key:
        return _cache[1]
    strs = sec["strs"]
    idx = FrameIndex()
    for u in sec["units"].values():
        for row in u["d"]:
            idx.add(_descr_from_json(row, strs))
    _cache = (key, idx, sec)
    return idx


def get_index(include_stdlib: bool = False, rebuild: bool = False) -> FrameIndex:
    """Lazy accessor: stored index, else parse the units of the program model and save it."""
    sec = _section()
    stale = sec is None or (include_stdlib and sec.get("scope") != "all")
    if rebuild or stale:
        model = get_program_model()
        parsed = parse_units(model, include_stdlib or (sec or {}).get("scope") == "all")
        save_index(parsed)
    idx = load_index()
    assert idx is not None
    return idx


# --------------------------------------------------------------------------- queries


def retaddr_of_call(ea: int) -> int | None:
    """Return address of the call instruction at ``ea`` (``None`` if it is not a call)."""
    if not idaapi.is_call_insn(ea):
        return None
    return ida_bytes.get_item_end(ea)


def descr_at(retaddr: int, index: FrameIndex | None = None) -> FrameDescr | None:
    """Frame descriptor of the return address ``retaddr`` (the address after a call)."""
    idx = index or load_index()
    return idx.get(retaddr) if idx is not None else None


def _descr_near(ea: int, index: FrameIndex | None) -> FrameDescr | None:
    """Descriptor for ``ea`` = a return address, or the call instruction ending there."""
    idx = index or load_index()
    if idx is None:
        return None
    d = idx.get(ea)
    if d is not None:
        return d
    ret = retaddr_of_call(ea)
    return idx.get(ret) if ret is not None else None


def live_roots_at(ea: int, index: FrameIndex | None = None) -> list[Root] | None:
    """GC roots live across the call at ``ea`` (or with return address ``ea``); ``None`` if
    ``ea`` is not a known GC point."""
    d = _descr_near(ea, index)
    return list(d.live) if d is not None else None


def is_value_slot(ea: int, rsp_offset: int, index: FrameIndex | None = None) -> bool | None:
    """Does the stack slot ``[rsp+offset]`` hold a ``value`` across the call at ``ea``?

    ``None`` when ``ea`` is not a GC point (unknown, not "no"). ``False`` only means "not
    live as a root here" (dead, or an unboxed/raw word)."""
    roots = live_roots_at(ea, index)
    if roots is None:
        return None
    return any(r.kind is RootKind.STACK and r.offset == rsp_offset for r in roots)


def is_value_reg(ea: int, reg: str, index: FrameIndex | None = None) -> bool | None:
    """Does register ``reg`` hold a live ``value`` across the call at ``ea``? (see above)"""
    roots = live_roots_at(ea, index)
    if roots is None:
        return None
    return any(r.kind is RootKind.REG and r.reg_name == reg for r in roots)


def source_location(
    ea: int, index: FrameIndex | None = None, nearest: bool = False
) -> tuple[DebugInfo, ...] | None:
    """Source location chain (innermost first) of the GC point at ``ea``.

    ``nearest``: for an ``ea`` that is not a call, use the first following GC point of the same
    function (the best available guess of where this code comes from)."""
    idx = index or load_index()
    if idx is None:
        return None
    d = _descr_near(ea, idx)
    if d is None and nearest:
        func = ida_funcs.get_func(ea)
        if func is not None:
            after = [x for x in idx.in_range(ea, func.end_ea) if x.retaddr > ea]
            d = min(after, key=lambda x: x.retaddr, default=None)
    return d.debuginfo if d is not None else None


def function_slots(func_ea: int, index: FrameIndex | None = None) -> ft.FunctionSlots | None:
    """Stack slots that hold a ``value`` at some GC point of the function (for WP2.6)."""
    idx = index or load_index()
    func = ida_funcs.get_func(func_ea)
    if idx is None or func is None:
        return None
    return ft.function_value_slots(idx.in_range(func.start_ea, func.end_ea))


# --------------------------------------------------------------------------- apply


def comment_text(d: FrameDescr) -> str:
    return COMMENT_PREFIX + ft.describe(d)


@dataclass(slots=True)
class AnnotateResult:
    report: ApplyReport = field(default_factory=ApplyReport)
    outside_functions: list[int] = field(default_factory=list)  # retaddrs not in any function
    not_code: list[int] = field(default_factory=list)  # retaddrs whose previous item is no call

    def merge(self, other: AnnotateResult) -> None:
        self.report.merge(other.report)
        self.outside_functions += other.outside_functions
        self.not_code += other.not_code


def _is_call(ea: int) -> bool:
    """True if the code item at ``ea`` is a call. ``is_call_insn`` raises ValueError for an
    address that does not decode (data / unexplored bytes before a return address, seen on
    OCaml 5.5.2 binaries), which used to abort the whole annotation run."""
    if not ida_bytes.is_code(ida_bytes.get_flags(ea)):
        return False
    try:
        return bool(idaapi.is_call_insn(ea))
    except ValueError:
        return False


def annotate_descr(d: FrameDescr, result: AnnotateResult) -> None:
    """Comment the call instruction before ``d.retaddr`` (never replaces a foreign comment)."""
    ret = d.retaddr
    rep = result.report
    if d.return_to_c:
        rep.add_skip("return-to-C descriptor")
        return
    if ida_funcs.get_func(ret - 1) is None:
        result.outside_functions.append(ret)
        rep.add_skip("return address outside any function")
        return
    call = ida_bytes.prev_head(ret, 0)
    if call == ida_idaapi.BADADDR or ida_bytes.get_item_end(call) != ret or not _is_call(call):
        result.not_code.append(ret)
        rep.add_failure(ret, "no call instruction ends at the return address")
        return
    old = ida_bytes.get_cmt(call, False)
    if old and not old.startswith(COMMENT_PREFIX):
        rep.add_skip("foreign comment present")
        return
    text = comment_text(d)
    if old == text or ida_bytes.set_cmt(call, text, False):
        rep.add_ok()
    else:
        rep.add_failure(call, "set_cmt failed")


def annotate_units(parsed: ParsedProgram) -> AnnotateResult:
    """Apply the call-site comments of all parsed tables (idempotent)."""
    result = AnnotateResult()
    for i, t in enumerate(parsed.tables):
        if ida_kernwin.user_cancelled():
            log.warn("annotate frametables cancelled")
            break
        ida_kernwin.replace_wait_box(f"Camleon: frametable {t.unit} ({i + 1}/{len(parsed.tables)})")
        for d in t.descrs:
            try:
                annotate_descr(d, result)
            except Exception as exc:  # noqa: BLE001 - one bad descriptor must not abort the run (C8)
                result.report.add_failure(d.retaddr, f"{type(exc).__name__}: {exc}")
    return result


def alloc_size_mismatches(func_ea: int, index: FrameIndex | None = None) -> list[tuple[int, int, int]]:
    """Cross-check with the WP4.1 patterns: ``(retaddr, frametable words, pattern words)`` for
    every inline allocation whose ``sub r15, N`` differs from the descriptor of its GC call."""
    from src.core.patterns import Kind, find_all
    from src.ida import insn as ida_insn

    idx = index or load_index()
    if idx is None:
        return []
    insns, names = ida_insn.decode_with_names(func_ea)
    matches = find_all(insns, detect_idb_profile(), names)
    slow = {m.start_ea: m for m in matches if m.kind is Kind.GC_SLOWPATH}
    bad: list[tuple[int, int, int]] = []
    for m in matches:
        if m.kind is not Kind.ALLOC_INLINE:
            continue
        sp = slow.get(m.params["gc_label"])
        d = idx.get(sp.params["frame_ret"]) if sp is not None else None
        if d is None or d.alloc_total_words is None:
            continue
        if d.alloc_total_words != m.params["words"]:
            bad.append((d.retaddr, d.alloc_total_words, m.params["words"]))
    return bad


# --------------------------------------------------------------------------- actions


def _run(include_stdlib: bool) -> AnnotateResult | None:
    profile = detect_idb_profile()
    try:
        abi.require_supported(profile)
        model = get_program_model()
    except CamleonAnalysisError as exc:
        log.error(f"frametable: {exc}")
        return None
    ida_kernwin.show_wait_box("Camleon: parsing frametables...")
    try:
        parsed = parse_units(model, include_stdlib, profile)
        save_index(parsed)
        # Phase 2 / N12: the comments go on call instructions, so make sure they exist first
        from src.modules import code_repair

        try:
            code_repair.repair_tables(parsed.tables)
        except Exception as exc:  # noqa: BLE001 - a failed repair must not block the annotation
            log.error(f"code repair failed: {exc!r}")
        result = annotate_units(parsed)
    finally:
        ida_kernwin.hide_wait_box()
    n = sum(len(t.descrs) for t in parsed.tables)
    log.info(
        f"frametables ({parsed.scope} units, {len(parsed.tables)} tables, {n} descriptors, "
        f"{'legacy' if parsed.legacy_debuginfo else 'packed'} debuginfo): "
        + result.report.summary().splitlines()[0]
    )
    for t in parsed.tables:
        for e in t.errors[:3]:
            log.warn(f"frametable {t.unit}: {e}")
    if result.outside_functions:
        sample = ", ".join(log.fmt_ea(a) for a in result.outside_functions[:5])
        log.warn(
            f"{len(result.outside_functions)} return addresses lie outside any function "
            f"(missed code or functions?): {sample}"
        )
    if result.not_code:
        sample = ", ".join(log.fmt_ea(a) for a in result.not_code[:5])
        log.warn(f"{len(result.not_code)} return addresses do not follow a call insn: {sample}")
    return result


def annotate_frametables_all() -> None:
    """Action 'Annotate frametables (all units)': call-site comments for the user units."""
    try:
        _run(include_stdlib=False)
    except Exception as exc:  # never raise into IDA (contract C4)
        log.error(f"annotate frametables failed: {exc!r}")


def annotate_frametables_all_with_stdlib() -> None:
    """Action: same, including Stdlib, Camlinternal*, Std_exit and the startup unit."""
    try:
        _run(include_stdlib=True)
    except Exception as exc:
        log.error(f"annotate frametables failed: {exc!r}")
