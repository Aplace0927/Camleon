"""IDB upgrade path (Phase 2 / N4): bring an IDB written by an older Camleon up to date.

Plan and recognisers are pure (``src/core/migrate.py``). Here the steps touch the IDB:

====  ==========================================================================================
1->2  data items and struct members typed ``OCamlObjectHeader`` become ``OCamlBlockHeader``; the
      old type is deleted once nothing uses it
2->3  same for the pre-WP0.4 ``OCamlClosureInfo`` -> ``OCamlClosinfo``
3->4  generated closure structs (``OCamlClosure_a1_w2``, ``OCamlClosureSet_*``): members
      ``info<k>`` -> ``closinfo<k>`` (they are otherwise replaced only for re-identified blocks)
4->5  saved Hex-Rays lvar settings for r14/r15 (``Caml_state``, ``young_ptr_N``) that the first
      WP2.3 wrote are removed from EVERY function (and the hook-based typing that replaced them is
      switched on, so the pseudocode keeps its types); needs Hex-Rays, else the step is deferred
5->6  the generic ``OCaml block, ...`` comment on module blocks becomes ``OCaml module <Unit>...``
====  ==========================================================================================

Rules: a step only touches what Camleon owns (its type names, names that match its own naming,
comments with its prefix, lvar entries with its generated name and type); each is idempotent; each
logs one INFO line; a failing step logs ERROR and stops, leaving the store schema at the last
completed step (retried at the next open or by the "Upgrade Camleon data in this IDB" action).
Nothing here raises into IDA. A fresh IDB starts at the current schema and runs nothing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import ida_bytes
import ida_kernwin
import ida_nalt
import ida_segment
import ida_typeinf
import idautils

from src.core import migrate as plan
from src.ida import log, types
from src.modules import program

try:
    import ida_hexrays
except ImportError:  # no decompiler in this IDA
    ida_hexrays = None

_NTF = ida_typeinf.NTF_REPLACE | ida_typeinf.NTF_TYPE


@dataclass(frozen=True, slots=True)
class StepResult:
    done: bool = True  # False: cannot run now (precondition missing), retry at the next open
    detail: str = ""


# --------------------------------------------------------------------------- type plumbing


def _local_type_names() -> list[str]:
    til = types.til()
    out: list[str] = []
    for ordinal in range(1, ida_typeinf.get_ordinal_limit(til)):
        tif = ida_typeinf.tinfo_t()
        if tif.get_numbered_type(til, ordinal):
            name = tif.get_type_name()
            if name:
                out.append(name)
    return out


def _edit_udt(name: str, edit: Callable[[ida_typeinf.udt_type_data_t], int]) -> int:
    """Run ``edit`` on the members of struct ``name``; write the struct back if it changed anything."""
    tif = types.get_named_tinfo(name)
    udt = ida_typeinf.udt_type_data_t()
    if tif is None or not tif.is_udt() or not tif.get_udt_details(udt):
        return 0
    changed = edit(udt)
    if not changed:
        return 0
    new = ida_typeinf.tinfo_t()
    if not new.create_udt(udt) or new.set_named_type(types.til(), name, _NTF) != ida_typeinf.TERR_OK:
        log.warn(f"cannot rewrite struct {name}")
        return 0
    return changed


def _retype_members(old: str, new_tif: ida_typeinf.tinfo_t, names: list[str]) -> int:
    def edit(udt: ida_typeinf.udt_type_data_t) -> int:
        n = 0
        for m in udt:
            if m.type.get_type_name() == old:
                m.type = new_tif
                n += 1
        return n

    return sum(_edit_udt(name, edit) for name in names if name != old)


def _data_heads():
    """Every data item head outside code segments."""
    for i in range(ida_segment.get_segm_qty()):
        seg = ida_segment.getnseg(i)
        if seg is None or seg.type == ida_segment.SEG_CODE:
            continue
        ea = seg.start_ea
        while ea < seg.end_ea:
            if ida_bytes.is_data(ida_bytes.get_flags(ea)):
                yield ea
            ea = ida_bytes.next_head(ea, seg.end_ea)


def _items_typed(old: str) -> list[int]:
    out = []
    for ea in _data_heads():
        tif = ida_typeinf.tinfo_t()
        if ida_nalt.get_tinfo(tif, ea) and tif.get_type_name() == old:
            out.append(ea)
    return out


def _retype_everywhere(old: str, new: str) -> StepResult:
    """Move every use of local type ``old`` to ``new``; delete ``old`` when nothing uses it."""
    if not types.type_exists(old):
        return StepResult(detail=f"no {old} type, nothing to do")
    new_tif = types.get_named_tinfo(new)
    if new_tif is None:
        return StepResult(False, f"type {new} is not declared yet")
    members = _retype_members(old, new_tif, _local_type_names())
    items = _items_typed(old)
    moved = 0
    for ea in items:
        if ida_typeinf.apply_tinfo(ea, new_tif, ida_typeinf.TINFO_DEFINITE):
            moved += 1
        else:
            log.warn(f"cannot retype {log.fmt_ea(ea)} from {old} to {new}")
    left = len(_items_typed(old))
    if left == 0 and types.type_exists(old):
        deleted = ida_typeinf.del_named_type(types.til(), old, ida_typeinf.NTF_TYPE)
    else:
        deleted = False
    tail = f"deleted {old}" if deleted else f"kept {old} ({left} uses left)"
    return StepResult(detail=f"retyped {moved} data items and {members} struct members to {new}; {tail}")


# --------------------------------------------------------------------------- steps


def _step_header_type() -> StepResult:
    return _retype_everywhere(plan.OLD_HEADER_TYPE, plan.NEW_HEADER_TYPE)


def _step_closinfo_type() -> StepResult:
    return _retype_everywhere(plan.OLD_CLOSINFO_TYPE, plan.NEW_CLOSINFO_TYPE)


def _step_closure_structs() -> StepResult:
    def edit(udt: ida_typeinf.udt_type_data_t) -> int:
        n = 0
        for m in udt:
            new = plan.renamed_closinfo_member(m.name)
            if new is not None and m.type.get_type_name() in (
                plan.NEW_CLOSINFO_TYPE, plan.OLD_CLOSINFO_TYPE,
            ):
                m.name = new
                n += 1
        return n

    structs = members = 0
    for name in _local_type_names():
        if plan.is_closure_struct_name(name):
            n = _edit_udt(name, edit)
            members += n
            structs += 1 if n else 0
    return StepResult(detail=f"renamed {members} closinfo members in {structs} closure structs")


def _step_lvar_settings() -> StepResult:
    if ida_hexrays is None or not ida_hexrays.init_hexrays_plugin():
        return StepResult(False, "Hex-Rays decompiler unavailable")
    from src.modules import hexrays_regs

    regs = hexrays_regs.legacy_regs()
    removed = funcs = 0
    for ea in idautils.Functions():
        info = ida_hexrays.lvar_uservec_t()
        if not (ida_hexrays.restore_user_lvar_settings(info, ea) and len(info.lvvec)):
            continue  # nothing saved: skip the (slower) modify call
        n = hexrays_regs.forget_legacy_settings(ea, regs)
        if n:
            removed += n
            funcs += 1
    if removed:
        ida_hexrays.clear_cached_cfuncs()
        # the removed settings gave the pseudocode its Caml_state/young_ptr types: the hooks do now
        store = program.load_store()
        if not store.get(hexrays_regs.STORE_KEY):
            program.save_store({**store, hexrays_regs.STORE_KEY: True})
    return StepResult(detail=f"removed {removed} saved r14/r15 lvar settings from {funcs} functions")


def _step_module_comments() -> StepResult:
    from src.modules import modblock

    model = program.load_model()
    if model is None:
        return StepResult(detail="no program model, nothing to do")
    fixed = skipped = 0
    for unit in model.units:
        block = unit.module_block
        if block is None:
            continue
        old = ida_bytes.get_cmt(block, True) or ""
        if not plan.is_legacy_block_comment(old):
            continue
        fields = modblock.module_fields(unit.name)
        if not fields:
            skipped += 1  # never named: the next Identify rewrites it
            continue
        ida_bytes.set_cmt(block, modblock.module_comment(unit, fields), True)
        fixed += 1
    return StepResult(detail=f"rewrote {fixed} module block comments ({skipped} left for the next identify)")


_HANDLERS: dict[str, Callable[[], StepResult]] = {
    "header_type": _step_header_type,
    "closinfo_type": _step_closinfo_type,
    "closure_structs": _step_closure_structs,
    "lvar_settings": _step_lvar_settings,
    "module_comments": _step_module_comments,
}


# --------------------------------------------------------------------------- runner


def _set_schema(n: int) -> None:
    program.save_store({**program.load_store(), "schema": n})


def _has_legacy_artefacts() -> bool:
    return any(types.type_exists(t) for t in plan.LEGACY_TYPES)


def run() -> bool:
    """Apply every pending step. True if the IDB is at the current schema afterwards.

    Never raises: a failing step logs ERROR and stops (schema stays at the last completed step).
    """
    try:
        return _run()
    except Exception as exc:  # noqa: BLE001 - contract C4
        log.error(f"IDB upgrade failed: {type(exc).__name__}: {exc}")
        return False


def _run() -> bool:
    schema = program.store_schema()
    if schema is not None and schema > plan.CURRENT_SCHEMA:
        log.warn(f"this IDB's Camleon data (schema {schema}) is newer than this plugin ({plan.CURRENT_SCHEMA})")
        return False
    if schema is not None and plan.valid_schema(schema) is None:
        log.warn(f"unreadable Camleon store schema {schema!r}; IDB upgrade skipped")
        return False
    steps = plan.pending_steps(schema, legacy_artefacts=schema is None and _has_legacy_artefacts())
    if not steps:
        return True
    log.info(
        f"upgrading Camleon data in this IDB: schema {steps[0].from_schema} -> {plan.CURRENT_SCHEMA}"
    )
    for step in steps:
        tag = f"IDB upgrade {step.from_schema} -> {step.from_schema + 1} ({step.key}: {step.title})"
        try:
            res = _HANDLERS[step.key]()
        except Exception as exc:  # noqa: BLE001
            log.error(f"{tag} failed: {type(exc).__name__}: {exc}; stopping at schema {step.from_schema}")
            return False
        if not res.done:
            log.info(f"{tag} deferred: {res.detail}")
            return False
        _set_schema(step.from_schema + 1)
        log.info(f"{tag}: {res.detail}")
    store, gone = plan.drop_obsolete_keys(program.load_store())
    if gone:
        program.save_store(store)
        log.info(f"IDB upgrade: dropped obsolete store keys {gone}")
    return True


def upgrade_action() -> None:
    """Action: Upgrade Camleon data in this IDB (also what runs automatically at database open)."""
    before = program.store_schema()
    ida_kernwin.show_wait_box("Camleon: upgrading IDB data...")
    try:
        ok = run()
    finally:
        ida_kernwin.hide_wait_box()
    after = program.store_schema()
    if ok and before == after:
        log.info(f"Camleon data in this IDB is up to date (schema {after or plan.CURRENT_SCHEMA})")
