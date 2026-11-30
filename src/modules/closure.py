"""OCaml closures: analysis (pure, via src.core.closure) and application to the IDB.

Ref: ABI doc section 4 (layout), section 2 (calling convention); cmm_helpers.ml.
"""

from __future__ import annotations

import ida_funcs
import ida_kernwin
import ida_name

from src.core import abi
from src.core.abi import DEFAULT_PROFILE, Profile
from src.core.arity import (
    ClosureEntry,
    closure_map_from_json,
    closure_map_to_json,
    merge_closure_entries,
)
from src.core.closure import ClosureBlock, ClosureFn, decode_closure, entry_points
from src.core.memory import MemoryReader
from src.core.program import ProgramModel
from src.core.proto import ocaml_prototype
from src.core.report import ApplyReport
from src.core.scan import scan_static_blocks
from src.ida import log, naming, types
from src.ida.reader import IdaReader
from src.modules import mlvalue, proto_store, stdlib_names
from src.modules.user_io import FormResult, MultiChoiceSpec, NumberInputSpec, UserModal

CLOSINFO_TYPE = "OCamlClosinfo"
# Compatibility: the pre-WP0.4 WIP registered this type as ``OCamlClosureInfo``
# (misnamed fields arg_offset_bit/arg_offset/arity_bit). It is superseded by OCamlClosinfo.
LEGACY_CLOSINFO_TYPE = "OCamlClosureInfo"


class OCamlClosinfo:
    """Bitfield view of the closinfo word. Ref: mlvalues.h Make_closinfo.

    ``arity`` is a SIGNED 8-bit field (negative = tupled, caml_tuplifyN).
    """

    @classmethod
    def plugin_initialize(cls) -> bool:
        if IdaReader().word_size == 8:
            return types.ensure_struct(
                CLOSINFO_TYPE,
                [
                    "unsigned __int64 tagbit : 1",
                    f"unsigned __int64 startenv : {abi.CLOSINFO_STARTENV_BITS}",
                    f"__int64 arity : {abi.CLOSINFO_ARITY_BITS}",
                ],
            )
        return types.ensure_struct(
            CLOSINFO_TYPE,
            [
                "unsigned int tagbit : 1",
                f"unsigned int startenv : {32 - 1 - abi.CLOSINFO_ARITY_BITS}",
                f"int arity : {abi.CLOSINFO_ARITY_BITS}",
            ],
        )


# ---------------------------------------------------------------------------
# Analysis (no IDB mutation)
# ---------------------------------------------------------------------------


def analyze_closure(reader: MemoryReader, ea: int) -> ClosureBlock:
    """Decode the closure block at ``ea``. Raises CamleonAnalysisError (contract C3/C8)."""
    return decode_closure(reader, ea)


def _arity_tag(fn: ClosureFn) -> str:
    a = fn.closinfo.arity
    return f"t{-a}" if a < 0 else f"a{a}"


def closure_struct_name(block: ClosureBlock) -> str:
    """Struct name encoding the whole shape (contract C5).

    Single function: ``OCamlClosure_a<arity>_w<wosize>`` (tupled: ``OCamlClosure_t<n>_w<wosize>``).
    Several functions (infix): ``OCamlClosureSet_w<wosize>_<arity-signature>``, e.g.
    ``OCamlClosureSet_w5_a1a1``; the signature is needed because the same wosize
    can hold different function layouts.
    """
    w = block.header.wosize
    if len(block.funcs) == 1:
        return f"OCamlClosure_{_arity_tag(block.funcs[0])}_w{w}"
    return f"OCamlClosureSet_w{w}_{''.join(_arity_tag(f) for f in block.funcs)}"


def closure_struct_fields(block: ClosureBlock) -> list[str]:
    """Field declarations reflecting every word of the block."""
    multi = len(block.funcs) > 1
    fields: list[str] = []
    for k, fn in enumerate(block.funcs):
        sfx = str(k) if multi else ""
        if k > 0:
            fields.append(f"{mlvalue.HEADER_TYPE} infix{k}")
        fields.append(f"void *code{sfx}")
        fields.append(f"{CLOSINFO_TYPE} closinfo{sfx}")
        if fn.full_app is not None:
            fields.append(f"void *full_app{sfx}")
    for j in range(len(block.env)):
        fields.append(f"value env{j}")
    return fields


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


def apply_prototype(
    ea: int,
    arity: int,
    has_env: bool,
    profile: Profile = DEFAULT_PROFILE,
    *,
    source: str = "static",
    force: bool = False,
) -> tuple[bool, list[str]]:
    """Apply the OCaml ``__usercall`` prototype to the function at ``ea``.

    Returns ``(success, notes)``; notes (args 11+, passed via Caml_state) are also stored
    as a repeatable function comment. A prototype the user set by hand is kept
    (``src.modules.proto_store``) unless ``force`` (explicit user action); ``success`` is then
    still true. ``source`` is recorded (``static``/``heap``/``callsite``/``entry``/``user``).
    """
    func = ida_funcs.get_func(ea)
    if func is None:
        log.warn(f"no function at {log.fmt_ea(ea)}")
        return False, []
    name = ida_name.get_name(func.start_ea) or f"sub_{func.start_ea:X}"
    # S1: a Stdlib function the knowledge base knows gets its argument names (only when the arity agrees)
    decl, notes = ocaml_prototype(
        name, arity, has_env, profile, arg_names=stdlib_names.arg_names(func.start_ea, name, arity, profile)
    )
    out = proto_store.apply_guarded(func.start_ea, decl, source, force=force)
    if out is proto_store.Outcome.FAILED:
        return False, notes
    if not notes and (kb := stdlib_names.entry_of(func.start_ea, profile, name)) is not None and kb.arity == abs(arity):
        stdlib_names.annotate(func.start_ea, kb)
    if out is proto_store.Outcome.APPLIED:
        log.debug(f"prototype at {log.fmt_ea(func.start_ea)}: {decl}")
        if notes:
            types.set_func_cmt(func.start_ea, "Camleon: " + "; ".join(notes))
            log.info(f"{log.fmt_ea(func.start_ea)}: {'; '.join(notes)}")
    return True, notes


def apply_closure(
    block: ClosureBlock, profile: Profile = DEFAULT_PROFILE, report: ApplyReport | None = None
) -> ApplyReport:
    """Type the closure block, its header, and the prototypes of its functions.

    One block counts as one ok/failed entry in ``report``.
    """
    report = report if report is not None else ApplyReport()
    problems: list[str] = []
    has_env = len(block.env) > 0

    for fn, real in zip(block.funcs, entry_points(block)):
        ok, _ = apply_prototype(real, fn.closinfo.arity, has_env, profile)
        if not ok:
            problems.append(f"prototype at {log.fmt_ea(real)} (arity {fn.closinfo.arity})")

    sname = closure_struct_name(block)
    if not types.ensure_struct(sname, closure_struct_fields(block)):
        problems.append(f"declare {sname}")
    elif not types.apply_named_type(block.ea, sname):
        problems.append(f"apply {sname}")

    name = mlvalue.block_name(block.ea)
    if not name:
        name = f"OCamlClosure_{block.ea:X}"
        naming.safe_set_name(block.ea, name)
    if not mlvalue.apply_block_header(block.ea, name):
        problems.append("header type")

    if problems:
        report.add_failure(block.ea, "; ".join(problems))
    else:
        report.add_ok()
    return report


def identify_closure(
    ea: int, profile: Profile = DEFAULT_PROFILE, report: ApplyReport | None = None
) -> ApplyReport:
    """Analyze + apply the closure at ``ea``; errors are recorded in the report (C8)."""
    report = report if report is not None else ApplyReport()
    try:
        block = analyze_closure(IdaReader(), ea)
    except ValueError as exc:
        report.add_failure(ea, str(exc))
        return report
    return apply_closure(block, profile, report)


# ---------------------------------------------------------------------------
# WP1.6: closure map  code address -> what its closure block says
# ---------------------------------------------------------------------------

CLOSURE_MAP_KEY = "closure_map"


def collect_static_closures(
    model: ProgramModel, profile: Profile, include_stdlib: bool = False
) -> list[tuple[int, ClosureEntry]]:
    """``(real code address, entry)`` of every function of every static closure block.

    Blocks are found by header scan in the data range of each selected unit, so this works on
    stripped binaries and does not depend on any previous identify step.
    """
    from src.modules import objects  # local: objects imports this module

    reader = IdaReader()
    ranges = objects.ida_pointer_ranges()
    out: list[tuple[int, ClosureEntry]] = []
    for u in model.units:
        if (u.is_stdlib and not include_stdlib) or u.data[0] >= u.data[1]:
            continue
        for cand in scan_static_blocks(reader, u.data[0], u.data[1], profile, pointer_ranges=ranges):
            if cand.tag != abi.Tag.CLOSURE:
                continue
            try:
                block = decode_closure(reader, cand.ea)
            except ValueError:
                continue  # malformed: identify_range reports it
            has_env = len(block.env) > 0
            for fn, entry in zip(block.funcs, entry_points(block)):
                out.append((entry, ClosureEntry(fn.closinfo.arity, has_env, block.ea, "static")))
    return out


def save_closure_map(cmap: dict[int, ClosureEntry]) -> None:
    from src.modules import program  # local: program imports (transitively) this module

    program.save_store({**program.load_store(), CLOSURE_MAP_KEY: closure_map_to_json(cmap)})


def load_closure_map() -> dict[int, ClosureEntry]:
    """The stored closure map (``{}`` before the first prototype pass)."""
    from src.modules import program

    return closure_map_from_json(program.load_store().get(CLOSURE_MAP_KEY))


def closure_info(ea: int, cmap: dict[int, ClosureEntry] | None = None) -> ClosureEntry | None:
    """What the closure blocks say about the function at ``ea`` (WP1.6 API).

    Pass ``cmap=load_closure_map()`` when asking repeatedly: each call without it re-reads
    the store.
    """
    return (cmap if cmap is not None else load_closure_map()).get(ea)


def merge_closures(items: list[tuple[int, ClosureEntry]]) -> dict[int, ClosureEntry]:
    """Fold static and heap observations (static wins); conflicts are logged."""
    cmap, conflicts = merge_closure_entries(items)
    for ea in sorted(conflicts):
        log.warn(f"{log.fmt_ea(ea)}: closure blocks disagree on the arity (first one kept)")
    return cmap


# ---------------------------------------------------------------------------
# Interactive action
# ---------------------------------------------------------------------------


def _prompt_arity() -> tuple[int, bool] | None:
    modal = UserModal(
        title="Camleon",
        message="Enter the arity (number of arguments) for the current function",
    )
    modal.add_field(NumberInputSpec(
            key="Arity", label="Function Arity", default=1, fmt=ida_kernwin.Form.FT_DEC
        ))
    modal.add_field(
        MultiChoiceSpec(key="Env", label="Options", options=["Takes a closure environment (extra last arg)"])
    )

    status, response = modal.run()
    if status != FormResult.SUCCESS:
        return None

    arity = response.get("Arity")
    if not isinstance(arity, int) or arity < 0:
        log.error("invalid arity value")
        return None
    env = response.get("Env") or ()
    return arity, len(env) > 0


def fix_calling_convention_current() -> None:
    func = ida_funcs.get_func(ida_kernwin.get_screen_ea())
    if not func:
        log.error("no function found at current address")
        return

    answer = _prompt_arity()
    if answer is None:
        return
    arity, has_env = answer

    ok, _ = apply_prototype(func.start_ea, arity, has_env, source=proto_store.SOURCE_USER, force=True)
    if ok:
        log.info(
            f"applied OCaml calling convention to {log.fmt_ea(func.start_ea)} "
            f"(arity {arity}{', env' if has_env else ''})"
        )
    else:
        log.error(f"failed to apply OCaml calling convention at {log.fmt_ea(func.start_ea)}")
