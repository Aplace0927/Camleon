"""Repair code at frametable return addresses (Phase 2 / N12).

Every non-return-to-C frame descriptor says "a call instruction ends exactly here" (see
``src.core.coderepair``). On real binaries 15-20 such addresses per binary lie in bytes IDA left
as ``dq``/``db`` data or decoded as misaligned code (after jump tables, ``caml_raise_exn`` tails,
exception handlers reached only through ``lea r11, label``), so the function is truncated for
Hex-Rays. This module makes IDA's items between the frametable return addresses equal to the real
instruction sequence and makes sure a function owns the repaired code.

Analysis (read-only): ``scan_anchors`` classifies every return address. Apply: ``repair_code``
plans (pure ``coderepair.plan_segment``) and applies the plans. Conservative by construction:

* an item is only deleted when a consistent decode (anchor to anchor, ending in a call) proves it
  wrong; segments that do not decode are skipped and counted;
* items with a user name, a user comment or a non-plain-data type are never deleted;
* byte ranges of IDA switch tables are never touched, unless a return address lies inside the
  range (then the table is provably mis-sized and the span is repaired with a warning);
* idempotent: a second run finds every anchor fine and changes nothing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import ida_allins
import ida_auto
import ida_bytes
import ida_funcs
import ida_idaapi
import ida_kernwin
import ida_nalt
import ida_search
import ida_segment
import ida_typeinf
import ida_ua
import idaapi

from src.core import abi
from src.core.coderepair import (
    AnchorState,
    Decoded,
    Item,
    ItemKind,
    PlanStatus,
    SegmentPlan,
    anchor_state,
    build_segments,
    island_call,
    plan_segment,
)
from src.core.errors import CamleonAnalysisError
from src.core.program import ProgramModel
from src.core.report import ApplyReport
from src.ida import log

# Comments written by IDA / Camleon on code items; anything else on an item to delete is human.
_AUTO_COMMENT_PREFIXES = ("jumptable ", "[Camleon")
_MAX_TAIL = 0x1000  # longest tail of code adopted behind a return address
_MAX_LOGGED = 200  # per-repair INFO lines; the rest goes to DEBUG (the summary has the totals)


# --------------------------------------------------------------------------- IDA readers


def decode(ea: int) -> Decoded | None:
    """Decode the instruction at ``ea`` whatever IDA currently shows there (never mutates)."""
    insn = ida_ua.insn_t()
    try:
        n = ida_ua.decode_insn(insn, ea)
    except (ValueError, OverflowError):
        return None
    if n <= 0:
        return None
    try:
        call = bool(idaapi.is_call_insn(insn))
    except ValueError:
        call = False
    return Decoded(n, call, insn.itype == ida_allins.NN_nop)


def item_at(ea: int) -> Item:
    """The item (head, size, kind) covering ``ea``."""
    head = ida_bytes.get_item_head(ea)
    flags = ida_bytes.get_flags(head)
    size = max(ida_bytes.get_item_size(head), 1)
    if ida_bytes.is_code(flags):
        kind = ItemKind.CODE
    elif ida_bytes.is_align(flags):
        kind = ItemKind.ALIGN
    elif ida_bytes.is_unknown(flags):
        kind = ItemKind.UNKNOWN
    else:
        kind = ItemKind.DATA
    return Item(head, size, kind)


def items_overlapping(lo: int, hi: int) -> list[Item]:
    """Every item that overlaps ``[lo, hi)`` (the first and last may stick out)."""
    out: list[Item] = []
    ea = ida_bytes.get_item_head(lo)
    while ea < hi and ea != ida_idaapi.BADADDR:
        it = item_at(ea)
        out.append(it)
        ea = it.end
    return out


def _is_call_item(it: Item) -> bool:
    if it.kind is not ItemKind.CODE:
        return False
    try:
        return bool(idaapi.is_call_insn(it.ea))
    except ValueError:
        return False


def classify(retaddr: int) -> AnchorState:
    it = item_at(retaddr - 1)
    return anchor_state(
        it, _is_call_item(it), retaddr, ida_funcs.get_func(retaddr - 1) is not None
    )


def _in_exec_segment(ea: int) -> bool:
    seg = ida_segment.getseg(ea)
    return seg is not None and bool(seg.perm & ida_segment.SEGPERM_EXEC)


# --------------------------------------------------------------------------- analysis


@dataclass(slots=True)
class Scan:
    anchors: list[int]  # sorted, unique, executable, not return-to-C
    states: dict[int, AnchorState]  # state of every anchor
    suspects: list[int] = field(default_factory=list)  # junk items between the anchors
    ignored: int = 0  # addresses outside executable segments

    def bad(self) -> list[int]:
        return [a for a in self.anchors if self.states[a] is not AnchorState.OK]

    def counts(self) -> dict[str, int]:
        c = Counter(s.value for s in self.states.values())
        return {s.value: c.get(s.value, 0) for s in AnchorState}


def find_suspects(lo: int, hi: int) -> list[int]:
    """Data items (not ``align`` padding) and unexplored bytes inside ``[lo, hi)`` that lie inside a
    function: in OCaml code, between two calls, they are IDA's mistakes (``dq``/``db`` after a
    ``jmp``, exception handlers reached only through ``lea r11, label``). Outside functions they are
    the padding between units (``camlX.code_end`` / ``code_begin`` nops) and are left alone."""
    out: list[int] = []
    ea = lo
    while True:
        ea = ida_search.find_data(ea, ida_search.SEARCH_DOWN | ida_search.SEARCH_NEXT)
        if ea == ida_idaapi.BADADDR or ea >= hi:
            break
        if ida_funcs.get_func(ea) is not None and item_at(ea).kind is ItemKind.DATA:
            out.append(ea)
    ea = lo
    while True:
        ea = ida_bytes.next_unknown(ea, hi)
        if ea == ida_idaapi.BADADDR or ea >= hi:
            break
        if ida_funcs.get_func(ea) is not None:
            out.append(ea)
        ea += 1
    return out


def scan_anchors(retaddrs: Iterable[int], with_suspects: bool = True) -> Scan:
    """Classify the return addresses and find junk between them (no IDB mutation)."""
    anchors: list[int] = []
    ignored = 0
    for r in sorted(set(retaddrs)):
        if not _in_exec_segment(r - 1):
            ignored += 1
            continue
        anchors.append(r)
    scan = Scan(anchors, {a: classify(a) for a in anchors}, [], ignored)
    if with_suspects and anchors:
        scan.suspects = find_suspects(anchors[0], anchors[-1])
    return scan


def retaddrs_of(tables: Iterable) -> list[int]:
    """Return addresses of the descriptors of parsed frametables (``UnitTable``)."""
    return [d.retaddr for t in tables for d in t.descrs if not d.return_to_c]


# --------------------------------------------------------------------------- protection

_PLAIN_DATA = (
    ida_bytes.is_byte, ida_bytes.is_word, ida_bytes.is_dword, ida_bytes.is_qword,
)  # fmt: skip


def _protected_reason(it: Item) -> str | None:
    """Why ``it`` must not be deleted (``None`` = fine to delete)."""
    flags = ida_bytes.get_flags(it.ea)
    if ida_bytes.has_user_name(flags):
        return "user name"
    if it.kind is ItemKind.DATA and not any(f(flags) for f in _PLAIN_DATA):
        return "typed data"
    if it.kind is ItemKind.DATA and ida_nalt.get_tinfo(ida_typeinf.tinfo_t(), it.ea):
        return "typed data"
    for rpt in (False, True):
        c = ida_bytes.get_cmt(it.ea, rpt)
        if c and not c.startswith(_AUTO_COMMENT_PREFIXES):
            return "user comment"
    return None


_table_cache: dict[int, list[tuple[int, int]]] = {}


def forget() -> None:
    _table_cache.clear()


def switch_tables(func_start: int) -> list[tuple[int, int]]:
    """Byte ranges ``[start, end)`` of the jump tables of IDA switches of one function."""
    hit = _table_cache.get(func_start)
    if hit is not None:
        return hit
    out: list[tuple[int, int]] = []
    f = ida_funcs.get_func(func_start)
    if f is not None:
        ea = f.start_ea
        while ea < f.end_ea and ea != ida_idaapi.BADADDR:
            si = ida_nalt.get_switch_info(ea)
            if si is not None and si.jumps:
                n = si.get_jtable_size() * si.get_jtable_element_size()
                out.append((si.jumps, si.jumps + max(n, 1)))
            ea = ida_bytes.next_head(ea, f.end_ea)
    _table_cache[func_start] = out
    return out


def _table_conflict(lo: int, hi: int, anchors: Sequence[int]) -> tuple[int, int] | None:
    """A switch table overlapping ``[lo, hi)`` that no return address proves wrong."""
    seen: set[int] = set()
    for probe in (lo, hi - 1):
        f = ida_funcs.get_func(probe)
        if f is None or f.start_ea in seen:
            continue
        seen.add(f.start_ea)
        for t0, t1 in switch_tables(f.start_ea):
            if t0 < hi and lo < t1 and not any(t0 < a <= t1 for a in anchors):
                return t0, t1
    return None


# --------------------------------------------------------------------------- apply


@dataclass(slots=True)
class RepairResult:
    report: ApplyReport = field(default_factory=ApplyReport)
    before: dict[str, int] = field(default_factory=dict)
    after: dict[str, int] = field(default_factory=dict)
    anchors: int = 0
    suspects_before: int = 0  # data/unexplored items between the return addresses
    suspects_after: int = 0
    segments_repaired: int = 0
    insns_created: int = 0
    items_deleted: int = 0
    islands: int = 0
    funcs_extended: int = 0
    still_bad: list[int] = field(default_factory=list)

    @property
    def bad_before(self) -> int:
        return sum(v for k, v in self.before.items() if k != AnchorState.OK.value)

    @property
    def bad_after(self) -> int:
        return sum(v for k, v in self.after.items() if k != AnchorState.OK.value)

    def summary(self) -> str:
        skips = ", ".join(f"{k}: {v}" for k, v in sorted(self.report.skip_reasons.items()))
        return (
            f"{self.anchors} return addresses, {self.bad_before} not a call item before -> "
            f"{self.bad_after} after, junk items between them {self.suspects_before} -> "
            f"{self.suspects_after}; {self.segments_repaired} spans repaired "
            f"({self.insns_created} instructions created, {self.items_deleted} items undefined, "
            f"{self.islands} lone calls, {self.funcs_extended} functions extended), "
            f"skipped {self.report.skipped}{' (' + skips + ')' if skips else ''}, "
            f"failed {self.report.failed}"
        )


def _log_repair(res: RepairResult, msg: str) -> None:
    (log.info if res.segments_repaired + res.islands <= _MAX_LOGGED else log.debug)(msg)


def _apply_plan(plan: SegmentPlan, anchors: Sequence[int], res: RepairResult) -> bool:
    """Apply one repair plan; ``True`` when the IDB was changed."""
    rep = res.report
    lo, hi = plan.span
    for it in plan.delete:
        why = _protected_reason(it)
        if why is not None:
            rep.add_skip(f"item with {why}")
            log.debug(f"code repair {log.fmt_ea(lo)}: keeps {log.fmt_ea(it.ea)} ({why})")
            return False
    tab = _table_conflict(lo, hi, anchors)
    if tab is not None:
        rep.add_skip("switch table")
        log.debug(f"code repair {log.fmt_ea(lo)}: switch table {log.fmt_ea(tab[0])} in the way")
        return False
    flags = ida_bytes.DELIT_SIMPLE | ida_bytes.DELIT_NOTRUNC | ida_bytes.DELIT_KEEPFUNC
    for it in plan.delete:
        if not ida_bytes.del_items(it.ea, flags, it.size):
            rep.add_failure(it.ea, "del_items failed")
            return False
        res.items_deleted += 1
    for ea, size in plan.create:
        n = ida_ua.create_insn(ea)
        if n != size:
            rep.add_failure(ea, f"create_insn returned {n}, expected {size}")
            return False
        res.insns_created += 1
    return True


def _adopt(retaddr: int, res: RepairResult) -> None:
    """Make a function own the code ending at ``retaddr`` (extends the preceding function)."""
    if ida_funcs.get_func(retaddr - 1) is not None:
        return
    start = ida_bytes.get_item_head(retaddr - 1)
    prev = ida_funcs.get_prev_func(start)
    if prev is None or prev.end_ea > start:
        res.report.add_skip("no function to extend")
        return
    # everything between the function end and the return address must be code, and no other
    # function may start there
    ea = prev.end_ea
    while ea < retaddr:
        if ida_funcs.get_func(ea) is not None or not ida_bytes.is_code(ida_bytes.get_flags(ea)):
            res.report.add_skip("gap before the return address is not plain code")
            return
        ea = ida_bytes.get_item_end(ea)
    # the code that follows (the rest of the block: stubs, ``ret``) belongs to the function too,
    # up to the next function or the first non-code item; trailing padding stays out
    end = ea = retaddr
    while ea != ida_idaapi.BADADDR and ea - retaddr < _MAX_TAIL:
        if ida_funcs.get_func(ea) is not None or not ida_bytes.is_code(ida_bytes.get_flags(ea)):
            break
        d = decode(ea)
        ea = ida_bytes.get_item_end(ea)
        if d is None or not d.is_nop:
            end = ea
    if ida_funcs.set_func_end(prev.start_ea, end):
        res.funcs_extended += 1
        log.info(
            f"code repair: function {log.fmt_ea(prev.start_ea)} extended to {log.fmt_ea(end)} "
            f"(return address {log.fmt_ea(retaddr)})"
        )
    else:
        res.report.add_failure(retaddr, "set_func_end failed")


def repair_code(retaddrs: Iterable[int]) -> RepairResult:
    """Make code of the bytes around the given frametable return addresses (idempotent)."""
    res = RepairResult()
    scan = scan_anchors(retaddrs)
    res.anchors = len(scan.anchors)
    res.before = scan.counts()
    res.suspects_before = len(scan.suspects)
    bad = scan.bad()
    segments, far = build_segments(scan.anchors, bad, scan.suspects)
    if not segments and not bad:
        res.after = dict(res.before)
        res.suspects_after = res.suspects_before
        return res
    log.debug(
        f"code repair: {len(bad)} bad anchors, {len(scan.suspects)} junk items, "
        f"{len(segments)} segments, {len(far)} far"
    )
    changed = False
    for seg in segments:
        if ida_kernwin.user_cancelled():
            log.warn("code repair cancelled")
            break
        try:
            plan = plan_segment(seg, decode, items_overlapping(seg.lo, seg.hi))
            if plan.status is PlanStatus.CONSISTENT:
                continue
            if plan.status is PlanStatus.UNSWEEPABLE:
                res.report.add_skip("no valid decode between return addresses")
                continue
            if _apply_plan(plan, scan.anchors, res):
                res.segments_repaired += 1
                res.report.add_ok()
                changed = True
                _log_repair(
                    res,
                    f"code repair {log.fmt_ea(seg.lo)}..{log.fmt_ea(seg.hi)}: "
                    f"{len(plan.create)} instructions created, {len(plan.delete)} items undefined",
                )
        except Exception as exc:  # noqa: BLE001 - one bad span must not abort the run (C8)
            res.report.add_failure(seg.lo, f"{type(exc).__name__}: {exc}")
    if changed:
        ida_auto.auto_wait()
    # lone calls for anchors whose segments could not be repaired
    for r in bad:
        if classify(r) in (AnchorState.NOT_CODE, AnchorState.MISALIGNED) and _island(r, res):
            changed = True
    if changed:
        ida_auto.auto_wait()
    for r in bad:  # functions must own the repaired code
        if classify(r) is AnchorState.NO_FUNCTION:
            _adopt(r, res)
    forget()
    after = scan_anchors(scan.anchors)
    res.after = after.counts()
    res.still_bad = after.bad()
    res.suspects_after = len(after.suspects)
    return res


def _island(retaddr: int, res: RepairResult) -> bool:
    """Create the lone call instruction ending at ``retaddr`` when its bytes are not code."""
    starts = island_call(retaddr, decode)
    if not starts:
        res.report.add_skip("no call encoding ends at the return address")
        return False
    start = starts[0]
    items = items_overlapping(start, retaddr)
    for it in items:
        if it.kind is ItemKind.CODE and it.ea >= start:
            continue
        if it.kind is not ItemKind.UNKNOWN and _protected_reason(it):
            res.report.add_skip("item with user data")
            return False
    if _table_conflict(start, retaddr, [retaddr]) is not None:
        res.report.add_skip("switch table")
        return False
    flags = ida_bytes.DELIT_SIMPLE | ida_bytes.DELIT_NOTRUNC | ida_bytes.DELIT_KEEPFUNC
    if not ida_bytes.del_items(start, flags, retaddr - start):
        res.report.add_failure(start, "del_items failed")
        return False
    n = ida_ua.create_insn(start)
    if n != retaddr - start:
        res.report.add_failure(start, f"create_insn returned {n}")
        return False
    res.islands += 1
    res.insns_created += 1
    res.report.add_ok()
    _log_repair(res, f"code repair {log.fmt_ea(start)}: lone call before {log.fmt_ea(retaddr)}")
    return True


# --------------------------------------------------------------------------- actions


def repair_program(model: ProgramModel, include_stdlib: bool = True) -> RepairResult | None:
    """Parse the frametables of the program model and repair code at their return addresses."""
    from src.modules import frametable
    from src.modules.symbol import detect_idb_profile

    profile = detect_idb_profile()
    try:
        abi.require_supported(profile)
        parsed = frametable.parse_units(model, include_stdlib, profile)
    except CamleonAnalysisError as exc:
        log.error(f"code repair: {exc}")
        return None
    return repair_tables(parsed.tables)


def repair_program_safe(model: ProgramModel, include_stdlib: bool = True) -> RepairResult | None:
    """``repair_program`` for the Identify pipeline: never raises (contract C8)."""
    try:
        return repair_program(model, include_stdlib)
    except Exception as exc:  # noqa: BLE001
        log.error(f"code repair failed: {exc!r}")
        return None


def repair_tables(tables: Iterable) -> RepairResult:
    res = repair_code(retaddrs_of(tables))
    if res.bad_before or res.suspects_before:
        log.info(f"code repair: {res.summary()}")
    else:
        log.info(f"code repair: {res.anchors} return addresses, all follow a call item")
    for ea, reason in res.report.failures[:5]:
        log.warn(f"code repair {log.fmt_ea(ea) if ea is not None else '?'}: {reason}")
    if res.still_bad:
        sample = ", ".join(log.fmt_ea(a) for a in res.still_bad[:5])
        log.warn(f"code repair: {len(res.still_bad)} return addresses still not a call item: {sample}")
    return res


def repair_code_action() -> None:
    """Action 'Repair code at frametable return addresses'."""
    try:
        from src.modules.program import get_program_model

        model = get_program_model()
        ida_kernwin.show_wait_box("Camleon: repairing code at frametable return addresses...")
        try:
            repair_program(model)
        finally:
            ida_kernwin.hide_wait_box()
    except Exception as exc:  # never raise into IDA (contract C4)
        log.error(f"repair code failed: {exc!r}")
