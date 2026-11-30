"""Type and name the ``r14`` / ``r15`` local variables in Hex-Rays pseudocode (WP2.3).

ocamlopt pins ``Caml_state`` to r14 and the minor-heap pointer to r15 (ABI doc section 2).
Hex-Rays shows them as ``_QWORD *v1; // r14`` / ``__int64 v2; // r15``; here every lvar living in
r14 becomes ``caml_domain_state *Caml_state`` and every lvar in r15 ``value *young_ptr[_N]``, so
``*(_QWORD *)(v1 + 40)`` reads ``Caml_state->exn_handler``.

Mechanism: Hex-Rays hooks, applied on every decompilation and **never persisted**.
``pre_structural`` (lvars allocated, ctree not built yet) sets the type, so field accesses are
rendered through ``caml_domain_state``; ``maturity(CMAT_FINAL)`` sets the names. The first
version stored *user lvar settings* instead; with the clean view (WP4.4) the r14/r15 variables
often disappear, and Hex-Rays then logged ``variable defea=... at r14 could not be found`` for
every stale setting (GUI test #3). Those legacy settings are removed by
:func:`apply_register_types_all`. A lvar name or type the user chose by hand is never touched.
The view is on after Identify All Units, remembered in the IDB (store key ``reg_types``) and
restored at database open.

Ref: asmcomp/amd64/proc.ml (r14/r15), runtime/caml/domain_state.tbl (struct per version).
"""

from __future__ import annotations

import re

import ida_funcs
import ida_idp
import ida_kernwin
import ida_lines
import ida_typeinf

from src.core import abi, regtypes
from src.core.program import ProgramModel
from src.core.regtypes import RegSpec
from src.core.report import ApplyReport
from src.ida import hxorder
from src.ida import log, types
from src.modules import mltypes

try:  # Hex-Rays is optional (the plugin must work without a decompiler license)
    import ida_hexrays
except ImportError:  # pragma: no cover
    ida_hexrays = None  # type: ignore[assignment]

STORE_KEY = "reg_types"


def _parse(decl: str) -> ida_typeinf.tinfo_t | None:
    tif = ida_typeinf.tinfo_t()
    if ida_typeinf.parse_decl(tif, types.til(), decl + ";", ida_typeinf.PT_SIL) is None:
        return None
    return tif


def _reg_number(name: str) -> int:
    """Microcode register number (``mreg_t``; r14 -> 120) for an IDA register name."""
    return ida_hexrays.reg2mreg(ida_idp.str2reg(name))


def _reg_of_loc(loc) -> int | None:
    return loc.reg1() if loc.is_reg1() else None


def _reg_of(lv) -> int | None:
    """Microcode register number of a register lvar, or None for stack/other lvars."""
    return _reg_of_loc(lv.location)


def _ensure_types(profile: abi.Profile) -> bool:
    """Whether ``caml_domain_state`` can safely interpret this profile's offsets."""
    if not mltypes.declare_domain_state(profile):
        log.warn(f"cannot declare {mltypes.DOMAIN_STATE_TYPE} for {profile.name}")
        return False
    return True


# --------------------------------------------------------------------------- the hooks


def type_lvars(lvars, *, domain_usable: bool = True) -> int:
    """Give every r14/r15 lvar without a hand-set type its OCaml type. Returns #changed."""
    n = 0
    for spec in regtypes.SPECS:
        if spec.reg == abi.DOMAIN_STATE_REG and not domain_usable:
            continue
        reg = _reg_number(spec.reg)
        tif = None
        for lv in lvars:
            if _reg_of(lv) != reg or lv.has_user_type:
                continue
            tif = tif or _parse(spec.type_decl)  # parsed per decompilation: til is per-IDB
            if tif is None:
                break
            if str(lv.type()) != str(tif) and lv.set_lvar_type(tif):
                n += 1
    return n


def name_lvars(lvars, *, domain_usable: bool = True) -> int:
    """Name the r14/r15 lvars ``Caml_state`` / ``young_ptr[_N]`` (hand-given names kept)."""
    n = 0
    all_lvars = list(lvars)
    taken_all = {lv.name for lv in all_lvars}
    for spec in regtypes.SPECS:
        if spec.reg == abi.DOMAIN_STATE_REG and not domain_usable:
            continue
        reg = _reg_number(spec.reg)
        mine = [lv for lv in all_lvars if _reg_of(lv) == reg]
        if not mine:
            continue
        others = taken_all - {lv.name for lv in mine}
        names = regtypes.plan_names(
            spec.base_name, [(lv.name, lv.has_user_name) for lv in mine], others
        )
        for lv, name in zip(mine, names):
            if name is not None and lv.name != name:
                lv.name = name
                n += 1
    return n


_STUB_NAME = re.compile(r"^_\d+$")  # Hex-Rays strips a verb (make/get/...) from a callee name: Make_303 -> _303
_MEMBER = re.compile(r"\.(\w+)\s*$")
_CALLEE_STEM = re.compile(r"([A-Za-z][A-Za-z0-9]*)_\d+$")


def _plain(e) -> str:
    return ida_lines.tag_remove(e.print1(None)).strip()


def name_stub_lvars(cfunc) -> int:
    """Readable names for Hex-Rays stub locals such as ``_303`` (display only, user names kept).

    The module field the value is stored into wins (``caml_initialize(&camlX.MA, _303)`` -> ``MA``),
    else the callee it came from (``_303 = camlX_Make_303(..)`` -> ``Make_result``).
    """
    lvars = cfunc.get_lvars()
    stubs = {i for i, lv in enumerate(lvars) if not lv.has_user_name and _STUB_NAME.match(lv.name)}
    if not stubs:
        return 0
    field: dict[int, str] = {}
    callee: dict[int, str] = {}

    class _V(ida_hexrays.ctree_visitor_t):
        def __init__(self) -> None:
            super().__init__(ida_hexrays.CV_FAST)

        def visit_expr(self, e) -> int:
            if e.op == ida_hexrays.cot_call and e.a.size() == 2 and _plain(e.x) == "caml_initialize":
                v = e.a[1]
                while v.op == ida_hexrays.cot_cast:
                    v = v.x
                m = _MEMBER.search(_plain(e.a[0]))
                if v.op == ida_hexrays.cot_var and v.v.idx in stubs and m:
                    field.setdefault(v.v.idx, m.group(1))
            elif e.op == ida_hexrays.cot_asg and e.x.op == ida_hexrays.cot_var and e.x.v.idx in stubs:
                y = e.y
                while y.op == ida_hexrays.cot_cast:
                    y = y.x
                if y.op == ida_hexrays.cot_call:
                    m = _CALLEE_STEM.search(_plain(y.x))
                    if m:
                        callee.setdefault(e.x.v.idx, f"{m.group(1)}_result")
            return 0

    _V().apply_to(cfunc.body, None)
    taken = {lv.name for lv in lvars}
    n = 0
    for i in sorted(stubs):
        want = field.get(i) or callee.get(i)
        if not want or not want.isidentifier():
            continue
        name, k = want, 1
        while name in taken:
            k += 1
            name = f"{want}_{k}"
        taken.discard(lvars[i].name)
        lvars[i].name = name
        taken.add(name)
        n += 1
    return n


class _RegHooks(ida_hexrays.Hexrays_Hooks if ida_hexrays else object):
    def pre_structural(self, ct, cfunc, g) -> int:  # lvars allocated, no ctree yet
        try:
            type_lvars(cfunc.mba.vars, domain_usable=_usable_domain_now())
        except Exception as exc:  # noqa: BLE001 - decompilation must never fail because of us
            log.debug(f"register types: typing failed: {exc!r}")
        return 0

    def maturity(self, cfunc, new_maturity) -> int:
        if new_maturity == ida_hexrays.CMAT_FINAL:
            try:
                name_lvars(cfunc.get_lvars(), domain_usable=_usable_domain_now())
            except Exception as exc:  # noqa: BLE001
                log.debug(f"register types: naming failed: {exc!r}")
            try:
                name_stub_lvars(cfunc)
            except Exception as exc:  # noqa: BLE001
                log.debug(f"register types: stub names: {exc!r}")
        return 0


_hooks: _RegHooks | None = None
_domain_usable = False
_domain_profile: abi.Profile | None = None


def _usable_domain_now() -> bool:
    """Recheck after user edits to the local type while the hook remains installed."""
    return bool(
        _domain_usable and _domain_profile is not None
        and mltypes.domain_state_compatible(_domain_profile)
    )


def is_installed() -> bool:
    return _hooks is not None


def install(profile: abi.Profile | None = None) -> bool:
    """Start typing r14/r15 in every decompilation (idempotent). True when active."""
    global _hooks, _domain_usable, _domain_profile
    if ida_hexrays is None or not ida_hexrays.init_hexrays_plugin():
        return False
    if profile is None:
        from src.modules.symbol import detect_idb_profile

        profile = detect_idb_profile()
    if not profile.supported or not types.ensure_value_typedef():
        return False
    _domain_profile = profile
    _domain_usable = _ensure_types(profile)
    if _hooks is not None:  # re-hook: a hook object may outlive the database it was made for
        hxorder.detach("regs")
        _hooks = None
    h = _RegHooks()
    if not hxorder.attach("regs", h):
        log.error("cannot install the register-typing Hex-Rays hooks")
        return False
    _hooks = h
    return True


def uninstall() -> None:
    global _hooks, _domain_usable, _domain_profile
    if _hooks is not None:
        hxorder.detach("regs")
        _hooks = None
    _domain_usable = False
    _domain_profile = None


def _stored() -> bool:
    from src.modules import program

    return bool(program.load_store().get(STORE_KEY, False))


def _store(flag: bool) -> None:
    from src.modules import program

    store = program.load_store()
    if bool(store.get(STORE_KEY, False)) != flag:
        program.save_store({**store, STORE_KEY: flag})


def restore() -> None:
    """Re-install the hooks if the IDB had register typing enabled (call at database open)."""
    if _stored():
        install()


# --------------------------------------------------------------------------- legacy settings


class _ForgetLegacy(ida_hexrays.user_lvar_modifier_t if ida_hexrays else object):
    """Drop the saved r14/r15 settings that the first WP2.3 version wrote.

    Only entries carrying one of our generated names (``Caml_state``, ``young_ptr_2``...) and
    either no type or our type are removed: anything the user named or typed by hand stays.
    """

    def __init__(self, regs: dict[int, tuple[RegSpec, str | None]]):
        super().__init__()
        self.regs = regs
        self.removed = 0

    def modify_lvars(self, lvinf) -> bool:
        keep = []
        for e in lvinf.lvvec:
            spec_t = self.regs.get(_reg_of_loc(e.ll.location))
            if spec_t is not None:
                spec, our_type = spec_t
                ours_name = regtypes.is_generated_name(spec.base_name, e.name)
                typ = str(e.type) if not e.type.empty() else ""
                if ours_name and typ in ("", our_type):
                    self.removed += 1
                    continue
            keep.append(e)
        if not self.removed:
            return False
        saved = [ida_hexrays.lvar_saved_info_t(e) for e in keep]
        lvinf.lvvec.clear()
        for e in saved:
            lvinf.lvvec.push_back(e)
        return True


def _legacy_regs() -> dict[int, tuple[RegSpec, str | None]]:
    out: dict[int, tuple[RegSpec, str | None]] = {}
    for spec in regtypes.SPECS:
        tif = _parse(spec.type_decl)
        out[_reg_number(spec.reg)] = (spec, str(tif) if tif is not None else None)
    return out


def legacy_regs() -> dict[int, tuple[RegSpec, str | None]]:
    """Register -> (spec, our type) table for :func:`forget_legacy_settings` (Phase 2 / N4)."""
    return _legacy_regs()


def forget_legacy_settings(func_ea: int, regs=None) -> int:
    """Remove the persisted r14/r15 lvar settings of the first WP2.3 version. Returns #removed."""
    if ida_hexrays is None:
        return 0
    mod = _ForgetLegacy(regs if regs is not None else _legacy_regs())
    if ida_hexrays.modify_user_lvars(func_ea, mod) and mod.removed:
        ida_hexrays.mark_cfunc_dirty(func_ea)
    return mod.removed


# --------------------------------------------------------------------------- public API


def apply_register_types(func_ea: int, profile: abi.Profile | None = None) -> bool:
    """Make sure r14/r15 typing is active and the function carries no legacy settings.

    Returns True if something changed (hooks newly installed or legacy settings removed).
    """
    if ida_hexrays is None or not ida_hexrays.init_hexrays_plugin():
        return False
    func = ida_funcs.get_func(func_ea)
    if func is None:
        return False
    was = is_installed()
    if not install(profile):
        return False
    _store(True)
    removed = forget_legacy_settings(func.start_ea)
    if not was or removed:
        ida_hexrays.mark_cfunc_dirty(func.start_ea)
    return not was or removed > 0


def apply_register_types_all(
    model: ProgramModel | None = None,
    profile: abi.Profile | None = None,
    include_stdlib: bool = False,
) -> ApplyReport:
    """Turn r14/r15 typing on (hooks) and remove legacy saved settings in the selected units.

    The report counts one ``ok`` when the hooks get installed and one per function whose legacy
    settings were removed; a second call is a no-op.
    """
    report = ApplyReport()
    if ida_hexrays is None or not ida_hexrays.init_hexrays_plugin():
        log.warn("Hex-Rays decompiler unavailable: register types not applied")
        return report
    if profile is None:
        from src.modules.symbol import detect_idb_profile

        profile = detect_idb_profile()
    was = is_installed()
    if not install(profile):
        report.add_failure(None, "cannot install the Hex-Rays hooks")
        return report
    _store(True)
    if was:
        report.add_skip("hooks already installed")
    else:
        report.add_ok()
    if model is None:
        from src.modules import program

        model = program.get_program_model()
    regs = _legacy_regs()
    removed = 0
    for u in (u for u in model.units if include_stdlib or not u.is_stdlib):
        func = ida_funcs.get_func(u.code[0]) or ida_funcs.get_next_func(u.code[0])
        while func is not None and func.start_ea < u.code[1]:
            try:
                n = forget_legacy_settings(func.start_ea, regs)
                if n:
                    removed += n
                    report.add_ok()
            except Exception as exc:  # noqa: BLE001 - one bad function must not abort the run
                report.add_failure(func.start_ea, f"{type(exc).__name__}: {exc}")
            func = ida_funcs.get_next_func(func.start_ea)
    if not was or removed:
        ida_hexrays.clear_cached_cfuncs()
    log.info(
        f"register types (Caml_state/young_ptr): hooks {'already on' if was else 'on'}"
        + (f", {removed} legacy saved lvar settings removed" if removed else "")
    )
    return report


def apply_register_types_all_action() -> None:
    """Action: type Caml_state / young_ptr in every user-unit function."""
    from src.modules import symbol

    profile = symbol.prepare_profile()
    if profile is None:
        return
    if not types.ensure_value_typedef():
        log.error("cannot declare value type for register typing")
        return
    apply_register_types_all(None, profile)
    from src.ida import hexrays_views

    hexrays_views.refresh_all()


def apply_register_types_current_action() -> None:
    """Action: type Caml_state / young_ptr in the function at the cursor."""
    from src.modules import symbol

    func = ida_funcs.get_func(ida_kernwin.get_screen_ea())
    if func is None:
        log.error("no function at the cursor")
        return
    profile = symbol.prepare_profile()
    if profile is None:
        return
    if not types.ensure_value_typedef():
        log.error("cannot declare value type for register typing")
        return
    changed = apply_register_types(func.start_ea, profile)
    log.info(
        f"register types @ {log.fmt_ea(func.start_ea)}: "
        + ("applied" if changed else "already active")
    )
    from src.ida import hexrays_views

    hexrays_views.refresh_all()
