"""Automatic OCaml prototypes for every function of the program units (WP2.1, absorbs WP1.6).

Before this pass only functions reachable from a *static* closure block had an OCaml
``__usercall`` prototype. Everything else (the inner function of ``make_adder``, anonymous
``fun_NNN``, functor results, directly called local functions) stayed ``__int64 f()`` and
Hex-Rays cut the body at the first call. This module collects arity evidence from

1. static closure blocks in the data sections (``closure.collect_static_closures``),
2. closure allocations in code (``src.core.heapclos``: header + code pointer + closinfo),
3. ``camlX.entry`` (called without arguments by ``caml_program``),
4. argument registers set before direct calls (``src.core.callsites``),
5. (WP4.5, not yet) frametable/debuginfo -- see :func:`frametable_evidence`,

Without ``include_stdlib`` the stdlib units are not analysed, except for the *direct callees of
user code* (N8): a call ``camlStdlib__Printf_fprintf_431(...)`` needs the callee's prototype or
Hex-Rays shows no arguments and no result. For those functions only the cheap sources are used
(the static closure blocks of the units that contain a callee, plus the call sites in user code);
no function of a stdlib unit is decoded.

decides with :func:`src.core.arity.decide`, and applies the prototype through
``proto_store.apply_guarded`` (never over a user prototype). The merged static+heap closure
map is stored under the key ``closure_map`` of the ``$ camleon`` store (WP1.6; read it with
``closure.closure_info``).

Analysis/application are split (contract C3): :func:`plan_prototypes` does not mutate the IDB
except for storing the closure map in :func:`apply_prototypes_all`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import ida_bytes
import ida_funcs
import ida_kernwin
import idautils

from src.core import patterns
from src.core.abi import Profile
from src.core.arity import ClosureEntry, Decision, Evidence, Source, decide
from src.core.callsites import find_call_sites
from src.core.errors import CamleonAnalysisError
from src.core.heapclos import find_heap_closures
from src.core.program import ProgramModel, Unit
from src.core.report import ApplyReport
from src.ida import log, types
from src.ida.insn import decode_with_names
from src.modules import closure

try:  # Hex-Rays is optional
    import ida_hexrays
except ImportError:  # pragma: no cover
    ida_hexrays = None  # type: ignore[assignment]

_CANCEL_POLL = 16


@dataclass(slots=True)
class ProtoPlan:
    """Result of the analysis: per function evidence and decision."""

    decisions: dict[int, Decision | None] = field(default_factory=dict)
    evidence: dict[int, list[Evidence]] = field(default_factory=dict)
    closure_map: dict[int, ClosureEntry] = field(default_factory=dict)
    # N8: stdlib functions called directly from user code (they get a prototype too)
    stdlib_callees: set[int] = field(default_factory=set)

    def remaining(self) -> list[int]:
        """Functions without any usable evidence."""
        return [ea for ea, d in self.decisions.items() if d is None]


def selected_units(model: ProgramModel, include_stdlib: bool) -> list[Unit]:
    return [u for u in model.units if include_stdlib or not u.is_stdlib]


def unit_functions(unit: Unit) -> list[int]:
    if unit.code[0] >= unit.code[1]:
        return []
    return list(idautils.Functions(unit.code[0], unit.code[1]))


def _is_function_start(ea: int) -> bool:
    f = ida_funcs.get_func(ea)
    return f is not None and f.start_ea == ea


def _read_qword(ea: int) -> int | None:
    return ida_bytes.get_qword(ea) if ida_bytes.is_mapped(ea) else None


def frametable_evidence(model: ProgramModel) -> dict[int, list[Evidence]]:
    """Hook for WP4.5 (frametable/debuginfo facts): ``{function ea: [Evidence(FRAMETABLE, ..)]}``.

    TODO(WP4.5): derive arity from live argument slots / debuginfo when ``src/core/frametable``
    exists. Nothing is produced yet.
    """
    return {}


def plan_prototypes(
    model: ProgramModel, profile: Profile, include_stdlib: bool = False
) -> ProtoPlan:
    """Collect arity evidence for every function of the selected units and decide (no mutation)."""
    plan = ProtoPlan()
    units = selected_units(model, include_stdlib)
    funcs: dict[int, Unit] = {}
    for u in units:
        for fea in unit_functions(u):
            funcs[fea] = u
            plan.evidence[fea] = []
    # N8: stdlib units that user code may call into (code ranges of every non-startup stdlib unit)
    stdlib_names = (
        set()
        if include_stdlib
        else {u.name for u in model.units if u.is_stdlib and not u.is_startup}
    )
    callee_of: dict[int, Unit] = {}  # directly called stdlib function -> its unit

    stdlib_of: dict[int, Unit | None] = {}  # memo: call targets repeat a lot

    def stdlib_unit_of(ea: int) -> Unit | None:
        if not stdlib_names:
            return None
        if ea not in stdlib_of:
            u = model.code_unit_of(ea)
            stdlib_of[ea] = u if u is not None and u.name in stdlib_names else None
        return stdlib_of[ea]

    # 1. static closure blocks (of the selected units; stdlib units are added below, N8)
    static = closure.collect_static_closures(model, profile, include_stdlib)
    heap: list[tuple[int, ClosureEntry]] = []
    sites: dict[int, list[int]] = {}
    for i, (fea, _u) in enumerate(funcs.items()):
        if i % _CANCEL_POLL == 0 and ida_kernwin.user_cancelled():
            log.warn("prototype analysis cancelled")
            break
        insns, names = decode_with_names(fea)
        if not insns:
            continue
        # 2. closures allocated in this function
        allocs = patterns.find_alloc_inline(insns, profile, names) + patterns.find_alloc_call(
            insns, profile, names
        )
        for hc in find_heap_closures(insns, allocs, _read_qword):
            for fn in hc.funcs:
                heap.append(
                    (fn.entry, ClosureEntry(fn.arity, fn.has_env, hc.header_ea, "heap"))
                )
        # 4. direct call sites
        for site in find_call_sites(insns, _is_function_start, profile):
            if site.target in funcs:
                if site.nargs > 0:
                    sites.setdefault(site.target, []).append(site.nargs)
            elif (cu := stdlib_unit_of(site.target)) is not None:
                callee_of.setdefault(site.target, cu)
                if site.nargs > 0:
                    sites.setdefault(site.target, []).append(site.nargs)
    if callee_of:
        # N8: static closures of just the stdlib units that contain a direct callee
        units_hit = {u.name for u in callee_of.values()}
        sub = replace(
            model, units=tuple(u for u in model.units if u.name in units_hit)
        )
        static += closure.collect_static_closures(sub, profile, include_stdlib=True)
        plan.stdlib_callees = set(callee_of)
        for fea in callee_of:
            plan.evidence[fea] = []
    plan.closure_map = closure.merge_closures(static + heap)
    for fea, entry in plan.closure_map.items():
        if fea in plan.evidence:
            src = Source.STATIC if entry.kind == "static" else Source.HEAP
            plan.evidence[fea].append(Evidence(src, entry.arity, entry.has_env))
    # 3. unit entry functions take no argument
    for u in units:
        if u.entry is not None and u.entry in funcs:
            plan.evidence[u.entry].append(Evidence(Source.ENTRY, 0))
    for target, counts in sites.items():
        if target in plan.evidence:
            plan.evidence[target].extend(Evidence(Source.CALLSITE, n) for n in counts)
    for fea, evs in frametable_evidence(model).items():
        if fea in plan.evidence:
            plan.evidence[fea].extend(evs)
    for fea, evs in plan.evidence.items():
        plan.decisions[fea] = decide(evs)
    return plan


def _mark_dirty(ea: int) -> None:
    if ida_hexrays is not None:
        try:
            ida_hexrays.mark_cfunc_dirty(ea)
        except Exception as exc:  # pragma: no cover - best effort cache invalidation
            log.debug(f"mark_cfunc_dirty failed at {log.fmt_ea(ea)}: {exc}")


def apply_plan(plan: ProtoPlan, profile: Profile) -> ApplyReport:
    """Apply the decided prototypes (idempotent; user prototypes are kept)."""
    report = ApplyReport()
    for i, (fea, dec) in enumerate(plan.decisions.items()):
        if i % _CANCEL_POLL == 0:
            if ida_kernwin.user_cancelled():
                log.warn("applying prototypes cancelled (rerun to finish)")
                break
            if i % (_CANCEL_POLL * 64) == 0:
                ida_kernwin.replace_wait_box(
                    f"Camleon: applying OCaml prototypes ({i}/{len(plan.decisions)})"
                )
        if dec is None:
            report.add_skip("no arity evidence")
            continue
        before = types.type_text(fea)
        ok, _ = closure.apply_prototype(
            fea, dec.arity, dec.has_env, profile, source=dec.source.value
        )
        if not ok:
            report.add_failure(fea, "apply prototype")
        elif types.type_text(fea) == before:
            report.add_skip("unchanged or kept")
        else:
            report.add_ok()
            _mark_dirty(fea)
        for note in dec.notes:
            log.debug(f"{log.fmt_ea(fea)}: {note}")
    return report


def apply_prototypes_all(
    model: ProgramModel, profile: Profile, include_stdlib: bool = False
) -> ApplyReport:
    """Give every OCaml function of the selected units its prototype; store the closure map."""
    ida_kernwin.replace_wait_box("Camleon: collecting function arities...")
    plan = plan_prototypes(model, profile, include_stdlib)
    try:
        closure.save_closure_map(plan.closure_map)
    except CamleonAnalysisError as exc:
        log.warn(f"closure map not stored: {exc}")
    ida_kernwin.replace_wait_box("Camleon: applying OCaml prototypes...")
    report = apply_plan(plan, profile)
    by_src: dict[str, int] = {}
    for d in plan.decisions.values():
        if d is not None:
            by_src[d.source.value] = by_src.get(d.source.value, 0) + 1
    log.info(
        f"OCaml prototypes: {len(plan.decisions)} functions ({len(plan.stdlib_callees)} stdlib "
        f"callees of user code), {len(plan.remaining())} without evidence, decided by {by_src}; "
        f"{report.summary()}"
    )
    return report


# --------------------------------------------------------------------------- actions


def _run(include_stdlib: bool) -> None:
    from src.modules import program
    from src.modules.symbol import prepare_profile

    profile = prepare_profile()
    if profile is None:
        return
    try:
        model = program.get_program_model()
    except CamleonAnalysisError as exc:
        log.error(f"program model: {exc}")
        return
    ida_kernwin.show_wait_box("Camleon: OCaml prototypes...")
    try:
        apply_prototypes_all(model, profile, include_stdlib)
    except Exception as exc:  # contract C4: never raise into IDA
        log.error(f"apply prototypes failed: {exc}")
    finally:
        ida_kernwin.hide_wait_box()


def apply_prototypes_action() -> None:
    """Action 'Apply OCaml prototypes (all units)'."""
    _run(include_stdlib=False)


def apply_prototypes_stdlib_action() -> None:
    """Action 'Apply OCaml prototypes (incl. Stdlib)'."""
    _run(include_stdlib=True)
