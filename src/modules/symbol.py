"""Scan a compilation unit's static data and identify closures / strings.

Ref: ABI doc section 6 (``camlX.data_begin`` / ``camlX.data_end`` delimit the unit's data),
section 11 (stripping removes the local ``camlX.<n>`` labels: blocks are found by header,
see ``src.core.scan``, never by name).
"""

from __future__ import annotations

import ida_funcs
import ida_idaapi
import ida_kernwin
import ida_name
import ida_segment

from src.core import abi
from src.core.abi import DEFAULT_PROFILE, Profile, UnsupportedOCamlVersion, detect_profile
from src.core.mangling import parse_symbol
from src.core.report import ApplyReport
from src.core.scan import scan_static_blocks
from src.ida import log
from src.ida.reader import IdaReader
from src.modules import mltypes, objects
from src.modules.user_io import FormResult, StringInputSpec, UserModal

_CANCEL_POLL = 64


def ida_pointer_ranges() -> list[tuple[int, int]]:
    """``(start, end)`` of every loaded segment: where OCaml data/code pointers may point."""
    return objects.ida_pointer_ranges()


def identify_range(
    start_ea: int, end_ea: int, profile: Profile = DEFAULT_PROFILE
) -> ApplyReport:
    """Identify the static OCaml blocks found by header scan in ``[start_ea, end_ea)``.

    Non-interactive; works on stripped binaries (no ``camlX.<n>`` labels needed: names are
    only used to *name* blocks). Every block is typed/named through the tag registry in
    :mod:`src.modules.objects` (closures, strings, records/tuples/constructors, floats, custom
    blocks, ...); only infix headers are skipped (counted per tag). A malformed block is
    recorded in the report and never aborts the scan (C8). Raises :class:`UnsupportedOCamlVersion` for OCaml 4.x profiles.
    """
    abi.require_supported(profile)
    reader = IdaReader()
    report = ApplyReport()
    ranges = ida_pointer_ranges()
    candidates = scan_static_blocks(reader, start_ea, end_ea, profile, pointer_ranges=ranges)
    for i, cand in enumerate(candidates):
        if i % _CANCEL_POLL == 0 and ida_kernwin.user_cancelled():
            log.warn("scan cancelled")
            break
        # registry dispatch by tag (src.modules.objects.APPLIERS); never raises (C8)
        objects.identify_object(
            cand.ea, profile, report, tag=cand.tag, pointer_ranges=ranges
        )
    log.info(
        f"scanned {log.fmt_ea(start_ea)}..{log.fmt_ea(end_ea)}: {len(candidates)} static "
        f"blocks, {report.summary()}"
        + (f" (skipped: {report.skip_reasons})" if report.skip_reasons else "")
    )
    return report


def detect_idb_profile() -> Profile:
    """Guess the OCaml version profile from the names present in the IDB."""
    size = ida_name.get_nlist_size()
    names = (ida_name.get_nlist_name(i) for i in range(size))
    return detect_profile(n for n in names if n.startswith("caml"))


def unit_data_symbols(symbol: str, profile: Profile = DEFAULT_PROFILE) -> tuple[str, str] | None:
    """``(camlX.data_begin, camlX.data_end)`` for the unit of ``symbol`` (``__`` in 5.0)."""
    sym = parse_symbol(symbol, prefer_sep=profile.symbol_sep)
    unit = sym.unit
    if unit is None:
        return None
    sep = sym.sep or profile.symbol_sep
    return f"caml{unit}{sep}data_begin", f"caml{unit}{sep}data_end"


def _symbol_under_cursor() -> str:
    ea = ida_kernwin.get_screen_ea()
    name = ida_name.get_name(ea)
    if not name:
        func = ida_funcs.get_func(ea)
        if func:
            name = ida_name.get_name(func.start_ea)
    return name or ""


def _prompt_symbol_names(default_start: str, default_end: str) -> tuple[str, str] | None:
    modal = UserModal(
        title="Camleon",
        message="Unit static data range: camlX.data_begin .. camlX.data_end (blank = unit at the cursor)",
    )
    modal.add_field(
        StringInputSpec(key="StartSymbol", label="Data begin symbol", default=default_start)
    )
    modal.add_field(
        StringInputSpec(key="EndSymbol", label="Data end symbol", default=default_end)
    )

    status, response = modal.run()
    if status != FormResult.SUCCESS:
        return None
    return (response.get("StartSymbol") or "").strip(), (response.get("EndSymbol") or "").strip()


def prepare_profile(*, runtime_signatures: bool = True) -> Profile | None:
    """Detect the profile, declare version-dependent types and type the runtime helpers.

    Returns None (+ERROR) on OCaml 4.x. Runtime signatures (WP2.2) are idempotent, so every
    identify flow applies them once up front.
    """
    profile = detect_idb_profile()
    try:
        abi.require_supported(profile)
    except UnsupportedOCamlVersion as exc:
        log.error(f"stopping: {exc.reason}")
        return None
    if not mltypes.declare_domain_state(profile):
        log.warn(f"could not declare {mltypes.DOMAIN_STATE_TYPE} for {profile.name}")
    if runtime_signatures:
        from src.modules import runtime_sigs  # local import: runtime_sigs is optional tooling

        runtime_sigs.apply_runtime_signatures(profile)  # logs its own summary line
    return profile


def identify_unit_data() -> None:
    """Action: type the static data blocks of one unit (``camlX.data_begin .. data_end``).

    The range defaults to the unit of the symbol at the cursor; the dialog lets the user give
    other start/end symbols. Blocks are found by header scan, so names are optional.
    """
    profile = prepare_profile()
    if profile is None:
        return
    defaults = unit_data_symbols(_symbol_under_cursor(), profile) or ("", "")
    res = _prompt_symbol_names(*defaults)
    if res is None:
        return
    start_symbol, end_symbol = res
    # A blank field falls back to the unit under the cursor.
    start_symbol = start_symbol or defaults[0]
    end_symbol = end_symbol or defaults[1]
    if not start_symbol or not end_symbol:
        log.error("start/end symbols are required (no unit found under the cursor)")
        return

    start = ida_name.get_name_ea(ida_idaapi.BADADDR, start_symbol)
    end = ida_name.get_name_ea(ida_idaapi.BADADDR, end_symbol)
    for symbol, address in ((start_symbol, start), (end_symbol, end)):
        if address == ida_idaapi.BADADDR:
            log.error(f"'{symbol}' not found")
            return
    log.info(
        f"unit data range '{start_symbol}' @ {log.fmt_ea(start)} ~ "
        f"'{end_symbol}' @ {log.fmt_ea(end)} (profile {profile.name})"
    )

    ida_kernwin.show_wait_box("Camleon: identifying static data blocks...")
    try:
        identify_range(start, end, profile)
    finally:
        ida_kernwin.hide_wait_box()


def _selection_or_segment() -> tuple[int, int] | None:
    ok, sel_start, sel_end = ida_kernwin.read_range_selection(None)
    if ok and sel_start < sel_end:
        return sel_start, sel_end
    seg = ida_segment.getseg(ida_kernwin.get_screen_ea())
    if seg is None:
        return None
    return seg.start_ea, seg.end_ea


def identify_segment() -> None:
    """Header-scan the selection (or the segment at the cursor); needs no symbols at all."""
    profile = prepare_profile()
    if profile is None:
        return
    rng = _selection_or_segment()
    if rng is None:
        log.error("no selection or segment at the cursor")
        return
    log.info(
        f"scanning {log.fmt_ea(rng[0])}..{log.fmt_ea(rng[1])} by header (profile {profile.name}); "
        "whole-segment scans also see runtime/other-unit data and may include false positives"
    )
    ida_kernwin.show_wait_box("Camleon: scanning for static data blocks...")
    try:
        identify_range(rng[0], rng[1], profile)
    finally:
        ida_kernwin.hide_wait_box()
