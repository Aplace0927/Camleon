"""OCaml C calls as direct calls in Hex-Rays pseudocode (Phase 2 / N3).

OCaml calls an ``external`` through ``caml_c_call`` (target in ``rax``, the OCaml arguments are
already in the C argument registers) or, with more than six arguments, ``caml_c_call_stack_args``
(the rest on the stack, range in ``r12``/``r13``). With the fixed prototypes of
``config/runtime_sigs.toml`` Hex-Rays shows ``caml_c_call(caml_create_bytes, n, v3, v1, v2, v4,
v5)`` with five junk arguments, and hides the stack arguments of the second form. This pass shows

    v7 = caml_create_bytes(n);          caml_hash(3LL, 5LL, 7LL, 9LL);

* ``calls_done`` (*microcode*): the call to ``caml_c_call`` of a recognised site
  (``core.patterns`` ``C_CALL_ALLOC``: ``lea/mov rax, f; call caml_c_call``) keeps only ``f`` and
  the first ``arity`` arguments, so the unused argument registers are no longer live inputs
  (no ``value v3; // rsi`` locals). The arity comes from ``config/c_prims.toml``
  (``src/core/c_prims.py``) for the OCaml version of the IDB.
* ``hxe_maturity == CMAT_FINAL`` (*ctree*, displayed text only): ``caml_c_call(f, a1 .. ak)`` ->
  ``f(a1 .. an)`` (``n`` = table arity); ``caml_c_call_stack_args(f, a1 .. a6, end, begin)`` ->
  ``f(a1 .. an)`` where arguments past the sixth are rebuilt from the ``begin[i] = ...`` stores
  that precede the call (those stores are dropped). A callee that is not in the table (a user C
  stub) is still shown as a direct call, with the trailing arguments dropped that are provably
  junk (a local that is never assigned and used only as argument of C calls). A callee that is
  not a symbol is left alone.

Anything that does not match is left unchanged, and every exception is logged and swallowed:
decompilation must never fail because of this pass. noalloc externals are called directly after
a C-stack switch that the decompiler already hides (nothing to rewrite).

Toggle ``Edit/Camleon/Toggle C call view`` (persisted under ``"ccall_view"``, default ON through
Identify All Units); API ``install() / uninstall() / is_installed() / toggle() / restore() /
enable()``. The result is pseudocode, not compilable C.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import ida_hexrays
import ida_loader
import ida_nalt
import ida_name
import ida_typeinf

from src.core import abi, c_prims
from src.core import patterns as pat
from src.ida import hxorder
from src.ida import ctree, insn as ida_insn
from src.ida import log
from src.modules import program

STORE_KEY = "ccall_view"
C_CALL = "caml_c_call"
C_CALL_STACK_ARGS = "caml_c_call_stack_args"
STACK_ARGS_FIRST = 6  # SysV: the first six C arguments are in registers

_hooks: _CCallHooks | None = None
_sites: dict[int, dict[int, _Site]] = {}  # function entry -> {call insn ea: site}
_db: tuple[tuple[str, str], tuple[int, int, int]] | None = None


@dataclass(frozen=True, slots=True)
class _Site:
    ea: int  # the ``call caml_c_call*`` instruction
    func: str  # callee name ('' if ``rax`` was not loaded with a symbol)
    stack: bool


# --- version / table ------------------------------------------------------------------------------
def _db_key() -> tuple[str, str]:
    return (ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "", ida_nalt.retrieve_input_file_md5().hex())


def _version() -> tuple[int, int, int]:
    """OCaml version of the IDB (cached per database: detection scans every name)."""
    global _db
    key = _db_key()
    if _db is None or _db[0] != key:
        from src.modules import symbol  # local: keeps the module importable without symbol

        _db = (key, symbol.detect_idb_profile().version)
    return _db[1]


def prim_arity(name: str) -> int | None:
    """Arity of the C primitive ``name`` for this IDB's OCaml version (None: not in the table)."""
    return c_prims.load().arity(name, _version())


# --- sites (disassembly) ----------------------------------------------------------------------------
def find_sites(entry_ea: int) -> dict[int, _Site]:
    """``call caml_c_call`` / ``caml_c_call_stack_args`` instructions of a function."""
    insns, names = ida_insn.decode_with_names(entry_ea)
    ends = {i.end: i for i in insns}
    out: dict[int, _Site] = {}
    for stack, matcher in ((False, pat.find_c_call_alloc), (True, pat.find_c_call_stack_args)):
        for m in matcher(insns, abi.DEFAULT_PROFILE, names):  # the C-call matchers do not use the profile
            call = ends.get(m.end_ea)
            if call is None:
                continue
            func = m.params.get("func") if m.params.get("func_loaded", True) else ""
            out[call.ea] = _Site(call.ea, func or "", stack)
    return out


def _sites_of(entry_ea: int) -> dict[int, _Site]:
    sites = _sites.get(entry_ea)
    if sites is None:
        sites = find_sites(entry_ea)
        _sites[entry_ea] = sites
    return sites


# --- ctree helpers ----------------------------------------------------------------------------------
def _strip(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    while e.op == ida_hexrays.cot_cast:
        e = e.x
    return e


def _copy(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    return ida_hexrays.cexpr_t(e)


def _obj_name(e: ida_hexrays.cexpr_t) -> str:
    return pat.norm_name(ida_name.get_name(e.obj_ea) or "") if e.op == ida_hexrays.cot_obj else ""


def _callee_expr(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t | None:
    """The function symbol passed as first argument (``f`` or ``&f``), else ``None``."""
    c = _strip(e)
    if c.op == ida_hexrays.cot_ref:
        c = _strip(c.x)
    return c if c.op == ida_hexrays.cot_obj else None


def _make_call(ret: ida_typeinf.tinfo_t, fn: ida_hexrays.cexpr_t, args: list[ida_hexrays.cexpr_t],
               ea: int) -> ida_hexrays.cexpr_t:  # fmt: skip
    cargs = ida_hexrays.carglist_t()
    for a in args:
        carg = ida_hexrays.carg_t()
        carg.assign(a)
        cargs.push_back(carg)
    call = ida_hexrays.call_helper(ret, cargs, "")
    ctree.replace(call.x, _copy(fn))
    call.ea = ea
    return call


class _VarUses(ida_hexrays.ctree_visitor_t):
    """Occurrences of each local: in total, and as argument of ``caml_c_call*``."""

    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.total: dict[int, int] = {}
        self.in_ccall: dict[int, int] = {}

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op == ida_hexrays.cot_var:
            idx = e.v.idx
            self.total[idx] = self.total.get(idx, 0) + 1
        return 0


def _count_uses(cfunc: ida_hexrays.cfunc_t) -> _VarUses:
    uses = _VarUses()
    uses.apply_to(cfunc.body, None)

    class _InCall(ida_hexrays.ctree_visitor_t):
        def __init__(self) -> None:
            super().__init__(ida_hexrays.CV_FAST)

        def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
            if e.op == ida_hexrays.cot_call and _obj_name(_strip(e.x)) in (C_CALL, C_CALL_STACK_ARGS):
                for a in list(e.a)[1:]:
                    s = _strip(a)
                    if s.op == ida_hexrays.cot_var:
                        uses.in_ccall[s.v.idx] = uses.in_ccall.get(s.v.idx, 0) + 1
            return 0

    _InCall().apply_to(cfunc.body, None)
    return uses


def _is_junk(a: ida_hexrays.cexpr_t, cfunc: ida_hexrays.cfunc_t, uses: _VarUses) -> bool:
    """A local that nothing assigns and only C-call argument lists mention: an unused register."""
    s = _strip(a)
    if s.op != ida_hexrays.cot_var:
        return False
    idx = s.v.idx
    lv = cfunc.get_lvars()[idx]
    return not lv.is_arg_var and uses.total.get(idx, 0) == uses.in_ccall.get(idx, 0)


# --- stack arguments ----------------------------------------------------------------------------------
def _stack_slot(lhs: ida_hexrays.cexpr_t, var: int) -> int | None:
    """``i`` when ``lhs`` is ``var[i]`` / ``*var`` / ``var`` (the first slot of the stack range)."""
    if lhs.op == ida_hexrays.cot_var:
        return 0 if lhs.v.idx == var else None
    if lhs.op == ida_hexrays.cot_ptr:
        b = _strip(lhs.x)
        return 0 if b.op == ida_hexrays.cot_var and b.v.idx == var else None
    if lhs.op == ida_hexrays.cot_idx:
        b, k = _strip(lhs.x), _strip(lhs.y)
        if b.op == ida_hexrays.cot_var and b.v.idx == var and k.op == ida_hexrays.cot_num:
            return int(k.numval())
    return None


def _pure(e: ida_hexrays.cexpr_t) -> bool:
    class _V(ida_hexrays.ctree_visitor_t):
        bad = False

        def visit_expr(self, x: ida_hexrays.cexpr_t) -> int:
            if x.op in (ida_hexrays.cot_call, ida_hexrays.cot_asg) or x.op >= ida_hexrays.cot_asgbor \
                    and x.op <= ida_hexrays.cot_asgumod or x.op in (ida_hexrays.cot_postinc,
                                                                    ida_hexrays.cot_postdec,
                                                                    ida_hexrays.cot_preinc,
                                                                    ida_hexrays.cot_predec):
                self.bad = True
            return 0

    v = _V(ida_hexrays.CV_FAST)
    v.apply_to_exprs(e, None)
    return not v.bad


# --- the rewriting visitor ---------------------------------------------------------------------------
class _Rewriter(ida_hexrays.ctree_visitor_t):
    def __init__(self, cfunc: ida_hexrays.cfunc_t, sites: dict[int, _Site]) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.cfunc = cfunc
        self.sites = sites
        self.uses = _count_uses(cfunc)
        self.rewritten = 0
        self.done: set[int] = set()  # ids of calls already rewritten by the block pass
        self.stack_vars: set[int] = set()  # stack-range locals the rewritten stack calls referred to

    # statements: stack arguments need the preceding stores --------------------------------------
    def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
        if ins.op == ida_hexrays.cit_block:
            try:
                self._block(ins.cblock)
            except Exception as exc:  # never raise into Hex-Rays
                log.error(f"C call view: {type(exc).__name__}: {exc} (block rewrite skipped)")
        return 0

    def _block(self, blk: ida_hexrays.cblock_t) -> None:
        items = list(blk)
        dead: list[ida_hexrays.cinsn_t] = []
        for i, st in enumerate(items):
            if st.op == ida_hexrays.cit_expr:
                ex = st.cexpr
            elif st.op == ida_hexrays.cit_return:
                ex = st.creturn.expr
            else:
                continue
            call = _strip(ex.y) if ex.op == ida_hexrays.cot_asg else _strip(ex)
            if call.op != ida_hexrays.cot_call or _obj_name(_strip(call.x)) != C_CALL_STACK_ARGS:
                continue
            try:
                self._stack_call(call, items, i, dead)
            except Exception as exc:  # never raise into Hex-Rays
                log.error(f"C call view: {type(exc).__name__}: {exc} (stack-args call left unchanged)")
        for d in dead:
            if not blk.remove(d):
                log.debug("C call view: could not drop a statement")

    def _stack_call(self, call: ida_hexrays.cexpr_t, items, i: int, dead: list) -> None:  # noqa: ANN001
        n_fixed = 1 + STACK_ARGS_FIRST
        if call.a.size() != n_fixed + 2:
            return
        fn = _callee_expr(call.a[0])
        if fn is None:
            return
        begin = _strip(call.a[n_fixed + 1])
        if begin.op == ida_hexrays.cot_ref:
            begin = _strip(begin.x)
        if begin.op != ida_hexrays.cot_var:
            return
        var = begin.v.idx
        slots: dict[int, tuple[ida_hexrays.cinsn_t, ida_hexrays.cexpr_t]] = {}
        j = i - 1
        while j >= 0:
            s = items[j]
            if s.op != ida_hexrays.cit_expr or s.cexpr.op != ida_hexrays.cot_asg:
                break
            k = _stack_slot(s.cexpr.x, var)
            if k is None or k in slots or not _pure(s.cexpr.y):
                break
            slots[k] = (s, s.cexpr.y)
            j -= 1
        name = _obj_name(fn)
        arity = prim_arity(name)
        regs = [call.a[k] for k in range(1, n_fixed)]
        n_seen = 0  # stack arguments actually stored before the call
        while n_seen in slots:
            n_seen += 1
        passed = STACK_ARGS_FIRST + n_seen
        if arity is None or arity < passed:
            # The call site is the ground truth: an ``external`` may bind more OCaml arguments
            # than the C prototype declares (``many7 ... = "unused_bc" "caml_hash"``, 7 arguments
            # for the 4-parameter ``caml_hash``), so every argument passed is shown.
            arity = passed
        n_stack = max(0, arity - STACK_ARGS_FIRST)
        if any(k not in slots for k in range(n_stack)):
            return  # an argument we cannot see: leave the call as it is
        args = [_copy(a) for a in regs[: min(arity, STACK_ARGS_FIRST)]]
        args += [_copy(slots[k][1]) for k in range(n_stack)]
        gone = {var}
        for a in (call.a[n_fixed], call.a[n_fixed + 1]):  # `(value *)&retaddr`, `v2`
            a = _strip(a)
            a = _strip(a.x) if a.op == ida_hexrays.cot_ref else a
            if a.op == ida_hexrays.cot_var:
                gone.add(a.v.idx)
        new = _make_call(call.type, fn, args, call.ea)
        ctree.replace(call, new)
        dead.extend(s for s, _ in slots.values())
        self.stack_vars |= gone
        self.rewritten += 1

    # plain caml_c_call --------------------------------------------------------------------------
    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op != ida_hexrays.cot_call:
            return 0
        try:  # the callee is cast when the microcode call was trimmed (its type no longer fits)
            if _obj_name(_strip(e.x)) == C_CALL:
                self._call(e)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"C call view: {type(exc).__name__}: {exc} (call left unchanged)")
        return 0

    def _call(self, e: ida_hexrays.cexpr_t) -> None:
        if e.a.size() < 1:
            return
        args = [e.a[k] for k in range(e.a.size())]
        fn = _callee_expr(args[0])
        if fn is None:
            return
        rest = args[1:]
        arity = prim_arity(_obj_name(fn))
        if arity is not None:
            if arity > len(rest):  # more than the six register arguments: not a caml_c_call
                return
            rest = rest[:arity]
        else:
            while rest and _is_junk(rest[-1], self.cfunc, self.uses):
                rest.pop()
        new = _make_call(e.type, fn, [_copy(a) for a in rest], e.ea)
        ctree.replace(e, new)
        self.rewritten += 1


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Rewrite one decompiled function in place; returns the number of rewritten call sites."""
    rw = _Rewriter(cfunc, _sites_of(cfunc.entry_ea))
    rw.apply_to(cfunc.body, None)
    if rw.stack_vars:
        _hide_unused(cfunc, rw.stack_vars)
    return rw.rewritten


def _hide_unused(cfunc: ida_hexrays.cfunc_t, candidates: set[int]) -> None:
    """Stop declaring the stack-range locals (``value v2[2]; _UNKNOWN *retaddr;``) that no
    expression refers to any more once the stack arguments are folded into the call."""
    uses = _VarUses()
    uses.apply_to(cfunc.body, None)
    lvars = cfunc.get_lvars()
    for idx in candidates:
        if uses.total.get(idx, 0) == 0 and not lvars[idx].is_arg_var:
            lvars[idx].clear_used()


# --- microcode: drop the unused argument registers ---------------------------------------------------------
def _trim_call(mba: ida_hexrays.mba_t, ins: ida_hexrays.minsn_t) -> bool:
    if ins.opcode != ida_hexrays.m_call or ins.l.t != ida_hexrays.mop_v:
        return False
    if pat.norm_name(ida_name.get_name(ins.l.g) or "") != C_CALL:
        return False
    site = _sites.get(mba.entry_ea, {}).get(ins.ea)
    if site is None or site.stack or not site.func:
        return False
    arity = prim_arity(site.func)
    if arity is None or arity > STACK_ARGS_FIRST:
        return False
    if ins.d.t != ida_hexrays.mop_f:
        return False
    ci = ins.d.f
    if ci.args.size() < 1 + arity:
        return False
    ci.args.resize(1 + arity)
    ci.solid_args = 1 + arity
    return True


def _trim_in(mba: ida_hexrays.mba_t, ins: ida_hexrays.minsn_t) -> int:
    """Trim ``ins`` and every call nested in its operands (``mov call(...), rax``)."""
    n = 1 if _trim_call(mba, ins) else 0
    for op in (ins.l, ins.r, ins.d):
        if op.t == ida_hexrays.mop_d:
            n += _trim_in(mba, op.d)
    return n


def trim_calls(mba: ida_hexrays.mba_t) -> int:
    """Keep only ``f`` and its ``arity`` arguments in every recognised ``caml_c_call``."""
    n = 0
    for i in range(mba.qty):
        ins = mba.get_mblock(i).head
        while ins is not None:
            n += _trim_in(mba, ins)
            ins = ins.next
    return n


class _CCallHooks(ida_hexrays.Hexrays_Hooks):
    def prolog(self, mba: ida_hexrays.mba_t, fc: Any, reachable_blocks: Any, decomp_flags: int) -> int:
        try:
            _sites[mba.entry_ea] = find_sites(mba.entry_ea)
        except Exception as exc:
            log.error(f"C call view: {type(exc).__name__}: {exc} in 0x{mba.entry_ea:X}")
        return 0

    def calls_done(self, mba: ida_hexrays.mba_t) -> int:
        try:
            trim_calls(mba)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"C call view: {type(exc).__name__}: {exc} (call info)")
        return 0

    def maturity(self, cfunc: ida_hexrays.cfunc_t, new_maturity: int) -> int:
        if new_maturity != ida_hexrays.CMAT_FINAL:
            return 0
        try:
            rewrite_cfunc(cfunc)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"C call view: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0


# --- public API -------------------------------------------------------------------------------------------
def is_installed() -> bool:
    return _hooks is not None


def install() -> bool:
    """Hook Hex-Rays (idempotent: every call unhooks and hooks anew from a clean state)."""
    global _hooks, _db
    if _hooks is not None:
        hxorder.detach("ccall")
        _hooks = None
    _db = None
    _sites.clear()
    if not ida_hexrays.init_hexrays_plugin():
        log.warn("C call view: Hex-Rays is not available")
        return False
    _hooks = _CCallHooks()
    if not hxorder.attach("ccall", _hooks):
        _hooks = None
        return False
    return True


def uninstall() -> None:
    global _hooks
    if _hooks is not None:
        hxorder.detach("ccall")
        _hooks = None
    _sites.clear()


def _stored() -> bool:
    return bool(program.load_store().get(STORE_KEY, False))


def _store(flag: bool) -> None:
    program.save_store({**program.load_store(), STORE_KEY: bool(flag)})


def restore() -> None:
    """Re-install the hook when the IDB had the view enabled (call after the database opens)."""
    if _stored():
        install()


def refresh_views() -> None:
    from src.ida import hexrays_views

    hexrays_views.refresh_all()


def toggle() -> None:
    """Action: switch the C call view on/off (persisted in the IDB)."""
    if is_installed():
        uninstall()
        _store(False)
        log.info("C call view: OFF")
    elif install():
        _store(True)
        log.info("C call view: ON")
    refresh_views()


def enable() -> bool:
    """Turn the view on and remember it (called by Identify All Units)."""
    if not install():
        return False
    _store(True)
    log.info("C call view: on")
    return True


__all__ = ["install", "uninstall", "is_installed", "toggle", "restore", "enable", "rewrite_cfunc"]
