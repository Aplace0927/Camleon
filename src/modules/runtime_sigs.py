"""Apply prototypes to OCaml runtime helpers (``caml_call_gc``, ``caml_raise_exn``...). WP2.2.

Analysis (table, generators) is pure and lives in ``src.core.runtime_sigs``; this module only
finds the matching functions in the IDB and applies the declaration / noreturn flag.
Idempotent: a function whose type already equals the declaration is left alone.

Ref: runtime/amd64.S, asmcomp/cmm_helpers.ml (see config/runtime_sigs.toml per entry).
"""

from __future__ import annotations

import ida_funcs
import ida_idaapi
import ida_name
import ida_nalt
import ida_segment
import ida_typeinf
import idautils

from src.core.abi import Profile, detect_profile
from src.core.report import ApplyReport
from src.core.runtime_sigs import ResolvedSig, SigTable, SigTableError
from src.ida import log, types

try:  # Hex-Rays is optional (the plugin must work without a decompiler license)
    import ida_hexrays
except ImportError:  # pragma: no cover
    ida_hexrays = None  # type: ignore[assignment]


def detect_idb_profile() -> Profile:
    """Guess the OCaml version profile from the ``caml*`` names present in the IDB."""
    size = ida_name.get_nlist_size()
    names = (ida_name.get_nlist_name(i) for i in range(size))
    return detect_profile(n for n in names if n.startswith("caml"))


def _same_type(ea: int, tif: ida_typeinf.tinfo_t) -> bool:
    cur = ida_typeinf.tinfo_t()
    return bool(ida_nalt.get_tinfo(cur, ea)) and str(cur) == str(tif)


def _parse(decl: str) -> ida_typeinf.tinfo_t | None:
    tif = ida_typeinf.tinfo_t()
    if ida_typeinf.parse_decl(tif, types.til(), decl, ida_typeinf.PT_SIL) is None:
        return None
    return tif


def _apply_one(ea: int, sig: ResolvedSig, report: ApplyReport) -> bool:
    """Set the prototype (and FUNC_NORET) at ``ea``. Returns True if the IDB changed."""
    tif = _parse(sig.decl)
    if tif is None:
        report.add_failure(ea, f"{sig.name}: cannot parse declaration: {sig.decl}")
        return False
    from src.modules import proto_store  # local: proto_store reads the program store

    changed = kept = False
    if not _same_type(ea, tif):
        # Never clobber a prototype the user set by hand (WP2.1 follow-up, see proto_store).
        out = proto_store.apply_guarded(ea, sig.decl, proto_store.SOURCE_RUNTIME)
        if out is proto_store.Outcome.FAILED:
            report.add_failure(ea, f"{sig.name}: apply_tinfo failed")
            return False
        if out is proto_store.Outcome.KEPT:
            log.info(f"{sig.name} at {log.fmt_ea(ea)}: user prototype kept, runtime signature not applied")
            kept = True
        changed = out is proto_store.Outcome.APPLIED
    elif proto_store.get_record(ea) is None:
        proto_store.set_record(ea, str(tif), proto_store.SOURCE_RUNTIME)
    func = ida_funcs.get_func(ea)
    if sig.noreturn and func is not None and func.start_ea == ea and not func.flags & ida_funcs.FUNC_NORET:
        func.flags |= ida_funcs.FUNC_NORET
        ida_funcs.update_func(func)
        changed = True
    if changed:
        report.add_ok()
        log.debug(f"runtime signature applied to {sig.name} at {log.fmt_ea(ea)} ({sig.ref})")
    else:
        report.add_skip("user prototype kept" if kept else "unchanged")
    return changed


def _is_extern(ea: int) -> bool:
    seg = ida_segment.getseg(ea)
    return seg is not None and seg.type == ida_segment.SEG_XTRN


def _thunk_target(func: ida_funcs.func_t) -> int | None:
    if not func.flags & ida_funcs.FUNC_THUNK:
        return None
    tgt, _ = ida_funcs.calc_thunk_func_target(func)
    return None if tgt == ida_idaapi.BADADDR else tgt


def apply_runtime_signatures(
    profile: Profile | None = None, table: SigTable | None = None
) -> ApplyReport:
    """Type every known runtime helper found in the IDB.

    Matches functions by name (decorations ``j_``, ``.``, ``@PLT`` stripped), also types
    extern/import slots and any PLT thunk that jumps to a typed helper. ``profile=None``
    detects the OCaml version from the IDB. Safe to call repeatedly.
    """
    report = ApplyReport()
    if profile is None:
        profile = detect_idb_profile()
    try:
        tab = table if table is not None else SigTable.load(profile=profile)
    except (SigTableError, OSError) as exc:
        log.error(f"cannot load runtime signature table: {exc}")
        report.add_failure(None, f"table: {exc}")
        return report
    if not types.ensure_value_typedef():
        report.add_failure(None, "cannot create the 'value' typedef")
        return report

    applied: dict[int, ResolvedSig] = {}
    for ea, name in idautils.Names():
        sig = tab.resolve(name)
        if sig is None:
            continue
        func = ida_funcs.get_func(ea)
        if (func is not None and func.start_ea == ea) or _is_extern(ea):
            _apply_one(ea, sig, report)
            applied[ea] = sig
    # PLT stubs / thunks with their own (unrelated) name that jump to a typed helper
    for fea in idautils.Functions():
        if fea in applied:
            continue
        func = ida_funcs.get_func(fea)
        tgt = _thunk_target(func) if func is not None else None
        if tgt is not None and tgt in applied:
            _apply_one(fea, applied[tgt], report)
    prims = apply_c_prim_signatures(profile, skip=set(applied))
    if ida_hexrays is not None and (report.ok or prims.ok):
        try:
            ida_hexrays.clear_cached_cfuncs()
        except Exception as exc:  # pragma: no cover - cache invalidation is best effort
            log.debug(f"clear_cached_cfuncs failed: {exc}")
    log.info(f"runtime signatures: {report.summary()}")
    return report


def apply_c_prim_signatures(profile: Profile, skip: set[int] | None = None) -> ApplyReport:
    """Type the runtime's C primitives (``caml_create_bytes``...) from ``config/c_prims.toml``.

    Without a prototype Hex-Rays logs ``using guessed type ... caml_create_bytes();`` for every
    function that calls one, and cannot show their arguments. Only functions whose name is
    exactly the primitive's are typed; ``skip`` holds addresses already typed from the runtime
    table; user prototypes are kept (proto_store). Primitives whose C types cannot be stated
    without the runtime headers (see ``c_prims.declaration``) are left alone.
    """
    from src.core import c_prims
    from src.modules import proto_store

    report = ApplyReport()
    try:
        table = c_prims.load()
    except (c_prims.PrimTableError, OSError) as exc:
        log.error(f"cannot load the C primitive table: {exc}")
        report.add_failure(None, f"table: {exc}")
        return report
    skip = skip or set()
    for ea, name in idautils.Names():
        if ea in skip or name not in table:
            continue
        func = ida_funcs.get_func(ea)
        if func is None or func.start_ea != ea:
            continue
        prim = table.lookup(name, profile.version)
        decl = c_prims.declaration(prim) if prim is not None else None
        if decl is None:
            report.add_skip("type not expressible")
            continue
        out = proto_store.apply_guarded(ea, decl, proto_store.SOURCE_RUNTIME)
        if out is proto_store.Outcome.APPLIED:
            report.add_ok()
        elif out is proto_store.Outcome.FAILED:
            report.add_failure(ea, f"{name}: cannot apply {decl}")
        else:
            report.add_skip(str(out))
    log.info(f"C primitive signatures: {report.summary()}")
    return report


def apply_runtime_signatures_action() -> None:
    """Action 'Apply runtime signatures': type the runtime helpers of the open IDB."""
    try:
        apply_runtime_signatures()
    except Exception as exc:  # contract C4: never raise into IDA
        log.error(f"apply runtime signatures failed: {exc}")
