"""OCaml closure calls as ``APPLY(f, x...)`` / ``PARTIAL(f, x...)`` in Hex-Rays pseudocode (WP2.4).

All meaning lives in ``src.core.closure_calls`` (pure, unit tested). This module is the Hex-Rays
adapter, a ``Hexrays_Hooks`` subclass with three parts:

1. ``hxe_prolog`` + ``hxe_build_callinfo`` (*microcode*): an indirect call ``call *code`` whose
   ``code`` was loaded from word 0 of the closure it passes (``mov code,[clos]``, see
   ``closure_calls.find_closure_call_sites``) gets the OCaml prototype
   ``value f(value arg@<rax>, value clos@<rbx>)``. Without it Hex-Rays prints ``(*a0)()`` and the
   arguments are lost. Nothing is stored in the IDB; the hook is just not called when OFF.
2. ``hxe_maturity == CMAT_FINAL`` (*ctree*, displayed text only, like the OCaml int view):

   * ``(*(value (**)(value, value))g)(x, g)``  ->  ``APPLY(g, x)``  (the callee is loaded from the
     very closure that is passed as last argument);
   * ``caml_applyN(a1 .. aN, f)``  ->  ``APPLY(f, a1 .. aN)``; for ``N >= 10`` the arguments past
     the register file are rebuilt from the ``Caml_state->extra_params[i] = ...`` stores that
     precede the call (those stores are dropped);
   * ``caml_curryN[_K](arg, f)`` -> ``PARTIAL(f, arg)`` (``APPLY`` for the last stage), and
     ``caml_curryN_K_app`` / ``caml_tuplifyN`` -> ``APPLY(f, ...)``;
   * with *clean decompilation* on (``CAML_ALLOC``): the allocation of a partial-application
     block ``[caml_curryN_k, closinfo, caml_curryN_k_app, arg, f]`` -> ``p = PARTIAL(f, arg)``.
     Those blocks are only built by the generated ``caml_curryN`` helpers (an ordinary
     ``add3 1`` becomes an eta-expanded ``fun_NNN`` closure, indistinguishable from any other
     2-ary lambda), so this shows up in the startup unit.

   Anything that does not match exactly is left alone, and any exception is logged and swallowed:
   decompilation must never fail because of this pass.

Toggle: ``Edit/Camleon/Toggle closure call view`` (default OFF, persisted in the netnode store
under ``"closure_view"``); API ``install() / uninstall() / is_installed() / toggle() /
restore()``. The result is pseudocode, not compilable C.
"""

from __future__ import annotations

from typing import Any

import ida_funcs
import ida_hexrays
import ida_idaapi
import ida_loader
import ida_name
import ida_nalt
import ida_typeinf

from src.core import abi
from src.core import closure_calls as core
from src.core import partial_eta
from src.ida import hxorder
from src.ida import ctree, insn as ida_insn
from src.ida import hx_cmts, log
from src.modules import program

STORE_KEY = "closure_view"
VALUE_TYPE = "value"
ALLOC_HELPER = "CAML_ALLOC"  # pseudo-call produced by the clean-decompilation pass (hexrays_gc)
CLOSURE_TAG = int(abi.Tag.CLOSURE)
MAX_ETA_WORDS = 12  # Phase 2 / S6: largest closure block tried as an eta closure (code..env)

_hooks: _ClosureHooks | None = None
_sites: dict[int, dict[int, core.ClosureCallSite]] = {}  # function entry -> call sites
_extra_range: tuple[tuple[str, str], tuple[int, int]] | None = None


# --- types ------------------------------------------------------------------------------------
def _value_tinfo() -> ida_typeinf.tinfo_t:
    tif = ida_typeinf.tinfo_t()
    if tif.get_named_type(ida_typeinf.get_idati(), VALUE_TYPE):
        return tif
    return ida_typeinf.tinfo_t(ida_typeinf.BT_INT64)


def closure_call_decl() -> str:
    """Prototype of a one-argument closure call: argument and closure in the OCaml arg registers."""
    a0, a1 = abi.INT_ARG_REGS[0], abi.INT_ARG_REGS[1]
    # an OCaml call destroys every allocatable register (proc.ml destroyed_at_oper)
    spoils = ",".join(r for r in (*abi.INT_ALLOC_REGS, *abi.FLOAT_ALLOC_REGS) if r != abi.RETURN_REG)
    return (
        f"{VALUE_TYPE} __usercall __spoils<{spoils}> closure_call@<{abi.RETURN_REG}>"
        f"({VALUE_TYPE} arg@<{a0}>, {VALUE_TYPE} clos@<{a1}>);"
    )


def _closure_proto() -> ida_typeinf.tinfo_t | None:
    """The closure-call type, parsed afresh: a cached tinfo would belong to a previous database."""
    tif = ida_typeinf.tinfo_t()
    if ida_typeinf.parse_decl(tif, None, closure_call_decl(), ida_typeinf.PT_SIL) is None:
        log.warn("closure view: cannot parse the closure-call prototype (run Identify first)")
        return None
    return tif


def _db_key() -> tuple[str, str]:
    """Identity of the open database (module state must not outlive it)."""
    return (ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "", ida_nalt.retrieve_input_file_md5().hex())


def extra_params_range() -> tuple[int, int]:
    """Byte range of ``extra_params`` in the domain state of the IDB's OCaml version."""
    global _extra_range
    key = _db_key()
    if _extra_range is None or _extra_range[0] != key:
        from src.modules import symbol  # local: keeps the module importable without symbol

        off = symbol.detect_idb_profile().domain_state.extra_params
        _extra_range = (key, (off, off + abi.NUM_EXTRA_PARAMS * abi.WORD_SIZE))
    return _extra_range[1]


# --- ctree helpers ----------------------------------------------------------------------------
def _strip(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    while e.op == ida_hexrays.cot_cast:
        e = e.x
    return e


def _closinfo_helper(e: ida_hexrays.cexpr_t) -> int | None:
    """Encoded closinfo of a ``CLOSINFO(arity, startenv)`` helper call (the tag view's spelling of
    the constant), else ``None``; the view may run before or after this one."""
    if e.op != ida_hexrays.cot_call or e.x.op != ida_hexrays.cot_helper or e.x.helper != "CLOSINFO":
        return None
    if e.a.size() != 2 or _strip(e.a[0]).op != ida_hexrays.cot_num or _strip(e.a[1]).op != ida_hexrays.cot_num:
        return None
    from src.core.closinfo import encode_closinfo

    return encode_closinfo(int(_strip(e.a[0]).numval()), int(_strip(e.a[1]).numval()))


# --- Phase 2 / S6: eta closures of known functions ---------------------------------------------
_eta: dict[tuple[int, int], partial_eta.EtaWrapper | None] = {}
_arities: dict[int, int] | None = None
_eta_db: tuple[str, str] | None = None


def _eta_caches() -> None:
    """Per-database caches (module state must not outlive its database)."""
    global _arities, _eta_db
    key = _db_key()
    if _eta_db != key:
        _eta.clear()
        _arities = None
        _eta_db = key


def forget_eta() -> None:
    """Drop the eta-wrapper caches (the closure map may have changed)."""
    global _arities, _eta_db
    _eta.clear()
    _arities = None
    _eta_db = None


def _callee_arity(ea: int) -> int | None:
    """Arity of the known function at ``ea`` (closure map: static blocks and heap closures)."""
    global _arities
    if _arities is None:
        from src.modules import closure

        _arities = {e: m.arity for e, m in closure.load_closure_map().items() if m.arity > 0}
    return _arities.get(ea)


def _eta_wrapper(entry: int, nparams: int) -> partial_eta.EtaWrapper | None:
    _eta_caches()
    key = (entry, nparams)
    if key not in _eta:
        f = ida_funcs.get_func(entry)
        res = None
        if f is not None and f.start_ea == entry and f.end_ea - entry <= 16 * partial_eta.MAX_WRAPPER_INSNS:
            res = partial_eta.analyse_eta_wrapper(ida_insn.decode_function(entry), nparams, _callee_arity)
        _eta[key] = res
    return _eta[key]


def _pure(e: ida_hexrays.cexpr_t) -> bool:
    return _strip(e).op in (ida_hexrays.cot_var, ida_hexrays.cot_obj, ida_hexrays.cot_num)


def _eta_partial_args(words: list[core.Word]) -> list[ida_hexrays.cexpr_t] | None:
    """``[callee, arg...]`` of the ``PARTIAL`` that the closure block ``words`` is, or ``None``.

    The block must be an eta closure (``partial_eta``) whose wrapper function is a pure register
    shuffle plus a tail call of a known function (proven from the machine code); every
    environment word the wrapper does not read must be a plain variable/constant (it is dropped).
    """
    shape = partial_eta.eta_block_shape(words)
    if shape is None:
        return None
    entry = _strip(shape.entry.expr)  # type: ignore[arg-type]
    if entry.op != ida_hexrays.cot_obj:
        return None
    wrapper = _eta_wrapper(entry.obj_ea, shape.arity)
    if wrapper is None:
        return None
    args = partial_eta.partial_args(shape, wrapper)
    if args is None:
        return None
    used = {d // abi.WORD_SIZE - shape.startenv for d in wrapper.env_disps}
    if any(not _pure(e) for k, e in enumerate(shape.env) if k not in used):  # type: ignore[arg-type]
        return None
    obj = ida_hexrays.cexpr_t()
    obj.op = ida_hexrays.cot_obj
    obj.obj_ea = wrapper.target
    obj.type = _value_tinfo()
    return [obj, *(_copy(a) for a in args)]  # type: ignore[arg-type]


def _same(a: ida_hexrays.cexpr_t, b: ida_hexrays.cexpr_t) -> bool:
    """Structural equality of two side-effect free expressions, ignoring casts."""
    a, b = _strip(a), _strip(b)
    if a.op != b.op:
        return False
    op = a.op
    if op == ida_hexrays.cot_var:
        return a.v.idx == b.v.idx
    if op == ida_hexrays.cot_obj:
        return a.obj_ea == b.obj_ea
    if op == ida_hexrays.cot_num:
        return a.numval() == b.numval()
    if op in (ida_hexrays.cot_ptr, ida_hexrays.cot_ref, ida_hexrays.cot_neg):
        return _same(a.x, b.x)
    if op in (ida_hexrays.cot_memptr, ida_hexrays.cot_memref):
        return a.m == b.m and _same(a.x, b.x)
    if op in (ida_hexrays.cot_add, ida_hexrays.cot_sub, ida_hexrays.cot_idx, ida_hexrays.cot_mul):
        return _same(a.x, b.x) and _same(a.y, b.y)
    return False  # calls, assignments...: never prove two evaluations equal


def _word_zero_base(callee: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t | None:
    """``g`` when ``callee`` is ``*g`` / ``g[0]`` / ``g->code`` (word 0 of ``g``), else ``None``."""
    c = _strip(callee)
    if c.op == ida_hexrays.cot_ptr:
        return c.x
    if c.op == ida_hexrays.cot_idx and _strip(c.y).op == ida_hexrays.cot_num and c.y.numval() == 0:
        return c.x
    if c.op == ida_hexrays.cot_memptr and c.m == 0:
        return c.x
    return None


def _copy(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    return ida_hexrays.cexpr_t(e)


def _helper(ret: ida_typeinf.tinfo_t, name: str, args: list[ida_hexrays.cexpr_t],
            ea: int) -> ida_hexrays.cexpr_t:  # fmt: skip
    cargs = ida_hexrays.carglist_t()
    for a in args:
        carg = ida_hexrays.carg_t()
        carg.assign(a)
        cargs.push_back(carg)
    call = ida_hexrays.call_helper(ret, cargs, name)
    call.ea = ea
    return call


def _fn_expr(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    """The function operand as written: drop the casts Hex-Rays added around a closure value."""
    e = _copy(e)
    while e.op == ida_hexrays.cot_cast:
        e = _copy(e.x)
    return e


def _symbol_name(e: ida_hexrays.cexpr_t) -> str:
    return ida_name.get_name(e.obj_ea) or ""


def _is_helper(e: ida_hexrays.cexpr_t, name: str) -> bool:
    return e.op == ida_hexrays.cot_helper and e.helper == name


def _extra_slot(e: ida_hexrays.cexpr_t) -> int | None:
    """``i`` when ``e`` is ``Caml_state->extra_params[i]`` (the typed form of WP2.3), else None."""
    if e.op != ida_hexrays.cot_idx or _strip(e.y).op != ida_hexrays.cot_num:
        return None
    m = e.x
    if m.op not in (ida_hexrays.cot_memptr, ida_hexrays.cot_memref):
        return None
    base = _strip(m.x)
    if base.op != ida_hexrays.cot_var:
        return None
    lo, _ = extra_params_range()
    if m.m != lo:
        return None
    return int(e.y.numval())


# --- the rewriting visitor ---------------------------------------------------------------------
class _Vars(ida_hexrays.ctree_visitor_t):
    def __init__(self, out: set[int]) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.out = out

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op == ida_hexrays.cot_var:
            self.out.add(e.v.idx)
        return 0

    @staticmethod
    def collect(e: ida_hexrays.cexpr_t, out: set[int]) -> None:
        _Vars(out).apply_to_exprs(e, None)


def _static_load(e: ida_hexrays.cexpr_t) -> bool:
    """A read with no effect: a constant, a variable, a symbol or a member of a static block (``camlUnit.f``)."""
    e = _strip(e)
    while e.op in (ida_hexrays.cot_memref, ida_hexrays.cot_memptr):
        e = _strip(e.x)
    return e.op in (ida_hexrays.cot_obj, ida_hexrays.cot_num, ida_hexrays.cot_var)


class _Loads(ida_hexrays.ctree_visitor_t):
    """``v = camlUnit.f;``-style statements (a pure load into a local) with their block."""

    def __init__(self, vars_: set[int]) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.vars = vars_
        self.found: list[tuple[ida_hexrays.cblock_t, ida_hexrays.cinsn_t, int]] = []

    def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
        if ins.op == ida_hexrays.cit_block:
            for st in ins.cblock:
                if st.op == ida_hexrays.cit_expr and st.cexpr.op == ida_hexrays.cot_asg:
                    x = st.cexpr.x
                    if x.op == ida_hexrays.cot_var and x.v.idx in self.vars and _static_load(st.cexpr.y):
                        self.found.append((ins.cblock, st, x.v.idx))
        return 0


def _drop_dead_loads(cfunc: ida_hexrays.cfunc_t, freed: set[int]) -> int:
    """``big3 = camlS12.big3;`` before a ``PARTIAL(big3_289, ..)``: the load only fed the closure block that is gone.
    Removed (statement and declaration) when the variable is not used any more; verified, rolled back."""
    refs = ctree.var_refs(cfunc.body)
    finder = _Loads({v for v in freed if refs.get(v) == 1})  # the load itself is the only mention left
    finder.apply_to(cfunc.body, None)
    undos = []
    for blk, st, idx in finder.found:
        undo = ctree.remove_stmt(blk, st)
        if undo is None:
            continue
        undos.append(undo)
        gone = ctree.unlist_var(cfunc, idx)
        if gone is not None:
            undos.append(gone)
    if not undos:
        return 0
    try:
        cfunc.verify(ida_hexrays.ALLOW_UNUSED_LABELS, True)
    except Exception:  # noqa: BLE001 - keep the plain statements
        for u in reversed(undos):
            u()
        return 0
    return len(finder.found)


class _Rewriter(ida_hexrays.ctree_visitor_t):
    def __init__(self, sites: dict[int, core.ClosureCallSite]) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.sites = sites
        self.applies = 0
        self.partials = 0
        self.freed: set[int] = set()  # locals that were stored into a closure block that became ``PARTIAL``

    # statements ----------------------------------------------------------------------------
    def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
        if ins.op == ida_hexrays.cit_block:
            try:
                self._block(ins.cblock)
            except Exception as exc:  # never raise into Hex-Rays
                log.error(f"closure view: {type(exc).__name__}: {exc} (block rewrite skipped)")
        return 0

    def _block(self, blk: ida_hexrays.cblock_t) -> None:
        items = list(blk)
        dead: list[ida_hexrays.cinsn_t] = []
        for i, st in enumerate(items):
            if any(st is d for d in dead):
                continue
            self._complete_apply_args(items, i, dead)
            self._partial_alloc(items, i, dead)
        for d in dead:
            if not blk.remove(d):  # structural equality: the statement itself or an identical twin
                log.debug("closure view: could not drop a statement")

    # partial application block ------------------------------------------------------------------
    def _partial_alloc(self, items, i: int, dead: list) -> None:  # noqa: ANN001
        st = items[i]
        if st.op != ida_hexrays.cit_expr:
            return
        asg = st.cexpr
        if asg.op != ida_hexrays.cot_asg or asg.x.op != ida_hexrays.cot_var:
            return
        call = _strip(asg.y)
        if call.op != ida_hexrays.cot_call or not _is_helper(call.x, ALLOC_HELPER):
            return
        if call.a.size() != 2 or call.a[0].op != ida_hexrays.cot_num:
            return
        wosize, tag = int(call.a[0].numval()), int(call.a[1].numval())
        if tag != CLOSURE_TAG or not 4 <= wosize <= MAX_ETA_WORDS or i + wosize >= len(items):
            return
        var = asg.x.v.idx
        words: list[core.Word] = []
        stores: list[ida_hexrays.cinsn_t] = []
        for k in range(wosize):
            s = items[i + 1 + k]
            if s.op != ida_hexrays.cit_expr or s.cexpr.op != ida_hexrays.cot_asg:
                return
            lhs, rhs = s.cexpr.x, s.cexpr.y
            if self._word_index(lhs, var) != k:
                return
            r = _strip(rhs)
            if r.op == ida_hexrays.cot_obj:
                words.append(core.WSym(_symbol_name(r), rhs))
            elif r.op == ida_hexrays.cot_num:
                words.append(core.WInt(int(r.numval()) & abi.WORD_MASK, rhs))
            elif (ci := _closinfo_helper(r)) is not None:  # S8's CLOSINFO(arity, startenv)
                words.append(core.WInt(ci, rhs))
            else:
                words.append(core.WOther(rhs))
            stores.append(s)
        res = core.recognise_partial_block(words) if wosize in (4, 5) else None
        if isinstance(res, core.PartialApp):
            args = [_fn_expr(res.fn), *(_copy(a) for a in res.args)]
        else:
            args = _eta_partial_args(words)  # Phase 2 / S6: eta closure of a known function
            if args is None:
                return
        new = _helper(asg.y.type, core.PARTIAL, args, asg.ea)
        ctree.replace(asg.y, new)
        dead.extend(stores)
        for s in stores:
            _Vars.collect(s.cexpr.y, self.freed)
        self.partials += 1

    @staticmethod
    def _word_index(lhs: ida_hexrays.cexpr_t, var: int) -> int | None:
        if lhs.op == ida_hexrays.cot_ptr:
            b = _strip(lhs.x)
            if b.op == ida_hexrays.cot_var:
                return 0 if b.v.idx == var else None
            # Phase 2 / S6: ``*(_QWORD *)(p + 8)`` when ``p`` is an integer-typed ``value``
            if b.op == ida_hexrays.cot_add:
                base, k = _strip(b.x), _strip(b.y)
                if base.op == ida_hexrays.cot_var and base.v.idx == var and k.op == ida_hexrays.cot_num:
                    off = int(k.numval())
                    if base.type.is_ptr():  # pointer arithmetic counts elements
                        off *= max(1, base.type.get_pointed_object().get_size())
                    return off // abi.WORD_SIZE if off % abi.WORD_SIZE == 0 else None
            return None
        if lhs.op == ida_hexrays.cot_idx:
            b, k = _strip(lhs.x), _strip(lhs.y)
            if b.op == ida_hexrays.cot_var and b.v.idx == var and k.op == ida_hexrays.cot_num:
                return int(k.numval())
        return None

    # caml_applyN with arguments in extra_params ---------------------------------------------------
    def _complete_apply_args(self, items, i: int, dead: list) -> None:  # noqa: ANN001
        st = items[i]
        if st.op == ida_hexrays.cit_expr:
            ex = st.cexpr
        elif st.op == ida_hexrays.cit_return:
            ex = st.creturn.expr
        else:
            return
        call = _strip(ex.y) if ex.op == ida_hexrays.cot_asg else _strip(ex)
        if call.op != ida_hexrays.cot_call or call.x.op != ida_hexrays.cot_obj:
            return
        h = core.parse_helper(_symbol_name(call.x))
        if h is None or h.kind is not core.HelperKind.APPLY:
            return
        total = h.nargs + 1
        have = call.a.size()
        if have >= total or have != len(abi.INT_ARG_REGS):
            return
        slots: dict[int, tuple[ida_hexrays.cinsn_t, ida_hexrays.cexpr_t]] = {}
        j = i - 1
        while j >= 0 and len(slots) < total - have:
            s = items[j]
            if s.op != ida_hexrays.cit_expr or s.cexpr.op != ida_hexrays.cot_asg:
                break
            k = _extra_slot(s.cexpr.x)
            if k is None or k in slots:
                break
            slots[k] = (s, s.cexpr.y)
            j -= 1
        if sorted(slots) != list(range(total - have)):
            return
        for k in range(total - have):
            carg = ida_hexrays.carg_t()
            carg.assign(_copy(slots[k][1]))
            call.a.push_back(carg)
        dead.extend(s for s, _ in slots.values())

    # expressions ------------------------------------------------------------------------------
    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op != ida_hexrays.cot_call:
            return 0
        try:
            self._call(e)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"closure view: {type(exc).__name__}: {exc} (call left unchanged)")
        return 0

    def _call(self, e: ida_hexrays.cexpr_t) -> None:
        x = e.x
        args = [_copy(a) for a in e.a]
        if x.op == ida_hexrays.cot_obj:
            res = core.recognise_call(core.Named(_symbol_name(x)), args)
        elif x.op == ida_hexrays.cot_helper:
            return
        else:
            base = _word_zero_base(x)
            if base is None:
                return
            res = core.recognise_call(
                core.Indirect(proven=e.ea in self.sites), args, loaded_from=base, same=_same
            )
        if res is None:
            return
        name = core.APPLY if isinstance(res, core.ApplyCall) else core.PARTIAL
        new = _helper(e.type, name, [_fn_expr(res.fn), *res.args], e.ea)
        ctree.replace(e, new)
        if name == core.APPLY:
            self.applies += 1
        else:
            self.partials += 1


class _CalleeNotes(ida_hexrays.ctree_visitor_t):
    """Phase 2 / S7: ``APPLY(env->g, x)`` whose closure is statically known gets a trailing comment
    ``// -> add_274`` on its statement (through ``src.ida.hx_cmts``: never kept in the saved user comments, a user comment wins)."""

    def __init__(self, targets: dict[int, int], cfunc: ida_hexrays.cfunc_t,
                 partials: dict[int, tuple[int, int]] | None = None) -> None:
        super().__init__(ida_hexrays.CV_PARENTS)
        self.targets = targets
        self.partials = partials or {}  # variable -> (code ea, arguments already given) of ``v = PARTIAL(f, ..)``
        self.cfunc = cfunc
        self.done: dict[int, list[str]] = {}

    def _through_partial(self, e: ida_hexrays.cexpr_t) -> int | None:
        """L1: ``APPLY(v, ..)`` with ``v = PARTIAL(f, a..)`` and exactly the arity of ``f`` in arguments: ``f``."""
        if e.a.size() < 2:
            return None
        base = _strip(e.a[0])
        got = self.partials.get(base.v.idx) if base.op == ida_hexrays.cot_var else None
        if got is None:
            return None
        code, given = got
        return code if given + e.a.size() - 1 == _callee_arity(code) else None

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op != ida_hexrays.cot_call or e.x.op != ida_hexrays.cot_helper or e.x.helper != core.APPLY:
            return 0
        tgt = self._through_partial(e)  # the function the closure was made from, not its eta wrapper
        if tgt is None:
            tgt = self.targets.get(e.ea)
        if tgt is None:
            return 0
        for i in range(self.parents.size() - 1, -1, -1):
            it = self.parents[i]
            if it.is_expr():
                continue
            st = it.cinsn
            if st.op in (ida_hexrays.cit_expr, ida_hexrays.cit_return, ida_hexrays.cit_if,
                         ida_hexrays.cit_switch, ida_hexrays.cit_while, ida_hexrays.cit_do,
                         ida_hexrays.cit_for):  # fmt: skip
                label = _target_label(tgt)
                if st.ea == ida_idaapi.BADADDR:  # a tail call's ``return``: give it the call's address
                    st.ea = e.ea
                if label and st.ea != ida_idaapi.BADADDR:
                    notes = self.done.setdefault(st.ea, [])
                    if label not in notes:
                        notes.append(label)
            break
        return 0

    def apply(self) -> None:
        for ea, notes in self.done.items():
            hx_cmts.put(self.cfunc, ea, ida_hexrays.ITP_SEMI, "-> " + ", ".join(notes), "closure")


class _PartialDefs(ida_hexrays.ctree_visitor_t):
    """``v = PARTIAL(f, a..)`` with ``f`` a known function and ``v`` assigned only there."""

    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.assigned: dict[int, int] = {}
        self.defs: dict[int, tuple[int, int]] = {}

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op in _ASSIGN_OPS and _strip(e.x).op == ida_hexrays.cot_var:
            v = _strip(e.x).v.idx
            self.assigned[v] = self.assigned.get(v, 0) + 1
            rhs = _strip(e.y)
            if (e.op == ida_hexrays.cot_asg and rhs.op == ida_hexrays.cot_call and _is_helper(rhs.x, core.PARTIAL)
                    and rhs.a.size() >= 1 and _strip(rhs.a[0]).op == ida_hexrays.cot_obj):
                f = ida_funcs.get_func(_strip(rhs.a[0]).obj_ea)
                if f is not None and f.start_ea == _strip(rhs.a[0]).obj_ea:
                    self.defs[v] = (f.start_ea, rhs.a.size() - 1)
        return 0


_ASSIGN_OPS = frozenset({
    ida_hexrays.cot_asg, ida_hexrays.cot_asgadd, ida_hexrays.cot_asgsub, ida_hexrays.cot_asgmul,
    ida_hexrays.cot_asgsshr, ida_hexrays.cot_asgushr, ida_hexrays.cot_asgshl, ida_hexrays.cot_asgbor,
    ida_hexrays.cot_asgxor, ida_hexrays.cot_asgband, ida_hexrays.cot_postinc, ida_hexrays.cot_postdec,
    ida_hexrays.cot_preinc, ida_hexrays.cot_predec,
})  # fmt: skip


def _target_label(ea: int) -> str:
    from src.core import envfields as names

    raw = ida_name.get_name(ea)
    return names.struct_label(raw) if raw else ""


class _CastCleaner(ida_hexrays.ctree_visitor_t):
    """``v = (value (**)(value, value))APPLY(...)`` -> ``v = APPLY(...)``.

    The closure-call prototype makes Hex-Rays type the variables that hold closures as pointers to
    function pointers; the cast it then needs around a *result* is noise next to ``APPLY``.
    """

    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op == ida_hexrays.cot_cast and e.type.is_ptr():
            c = e.x
            if c.op == ida_hexrays.cot_call and c.x.op == ida_hexrays.cot_helper \
                    and c.x.helper in core.PSEUDO_NAMES:
                # same call, typed as the cast target, so the assignment stays well typed
                ctree.replace(e, _helper(e.type, c.x.helper, [_copy(a) for a in c.a], c.ea))
        return 0


def _sites_of(entry_ea: int) -> dict[int, core.ClosureCallSite]:
    sites = _sites.get(entry_ea)
    if sites is None:  # not seen by hxe_prolog (rewrite_cfunc called directly)
        sites = {s.ea: s for s in core.find_closure_call_sites(ida_insn.decode_function(entry_ea))}
        _sites[entry_ea] = sites
    return sites


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Rewrite one decompiled function in place; returns the number of rewritten call sites."""
    sites = _sites_of(cfunc.entry_ea)
    rw = _Rewriter(sites)
    rw.apply_to(cfunc.body, None)
    if rw.applies or rw.partials:
        _CastCleaner().apply_to(cfunc.body, None)
    if rw.freed:
        try:
            _drop_dead_loads(cfunc, rw.freed)
        except Exception as exc:  # noqa: BLE001 - cosmetic
            log.debug(f"closure view: dead loads kept: {type(exc).__name__}: {exc}")
    if rw.applies:
        _note_callees(cfunc)
    return rw.applies + rw.partials


def _note_callees(cfunc: ida_hexrays.cfunc_t) -> None:
    """S7: annotate the ``APPLY`` calls whose closure is statically known (never raises)."""
    try:
        from src.modules import envfields

        targets = envfields.call_targets(cfunc.entry_ea)
        defs = _PartialDefs()
        defs.apply_to(cfunc.body, None)
        partials = {v: d for v, d in defs.defs.items() if defs.assigned.get(v) == 1}
        if targets or partials:
            notes = _CalleeNotes(targets, cfunc, partials)
            notes.apply_to(cfunc.body, None)
            notes.apply()
    except Exception as exc:  # noqa: BLE001
        log.error(f"closure view: {type(exc).__name__}: {exc} (callee notes skipped)")


# --- the hooks ----------------------------------------------------------------------------------
class _ClosureHooks(ida_hexrays.Hexrays_Hooks):
    def prolog(self, mba: ida_hexrays.mba_t, fc: Any, reachable_blocks: Any, decomp_flags: int) -> int:
        try:
            insns = ida_insn.decode_function(mba.entry_ea)
            _sites[mba.entry_ea] = {s.ea: s for s in core.find_closure_call_sites(insns)}
        except Exception as exc:
            log.error(f"closure view: {type(exc).__name__}: {exc} in 0x{mba.entry_ea:X}")
        return 0

    def build_callinfo(self, blk: ida_hexrays.mblock_t, out: ida_typeinf.tinfo_t) -> Any:
        try:
            tail = blk.tail
            if tail is None or tail.opcode != ida_hexrays.m_icall:
                return None
            if tail.ea not in _sites.get(blk.mba.entry_ea, {}):
                return None
            proto = _closure_proto()
            if proto is None:
                return None
            out.swap(ida_typeinf.tinfo_t(proto))
            return 1
        except Exception as exc:
            log.error(f"closure view: {type(exc).__name__}: {exc} (call info)")
            return None

    def maturity(self, cfunc: ida_hexrays.cfunc_t, new_maturity: int) -> int:
        if new_maturity != ida_hexrays.CMAT_FINAL:
            return 0
        try:
            rewrite_cfunc(cfunc)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"closure view: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0


# --- public API -----------------------------------------------------------------------------------
def is_installed() -> bool:
    return _hooks is not None


def install() -> bool:
    """Hook Hex-Rays (idempotent: every call unhooks and hooks anew from a clean state).

    Module state can outlive a database (idalib ``close_database``/``open_database`` in one
    process, e.g. the handout generator, which leaves this pass installed). The closure-call type
    used to be cached as a ``tinfo_t`` of the first database's type library: in the next database
    the call type was garbage (no ``APPLY`` at all, or an INTERR in the reverse order). The type is
    now parsed per call and the other caches are keyed by the database.
    """
    global _hooks, _extra_range
    if _hooks is not None:
        hxorder.detach("closure")
        _hooks = None
    _extra_range = None
    _sites.clear()
    forget_eta()
    if not ida_hexrays.init_hexrays_plugin():
        log.warn("closure view: Hex-Rays is not available")
        return False
    hx_cmts.install()
    _hooks = _ClosureHooks()
    if not hxorder.attach("closure", _hooks):
        _hooks = None
        return False
    return True


def uninstall() -> None:
    global _hooks
    if _hooks is not None:
        hxorder.detach("closure")
        _hooks = None
    _sites.clear()
    forget_eta()


def _stored() -> bool:
    return bool(program.load_store().get(STORE_KEY, False))


def _store(flag: bool) -> None:
    program.save_store({**program.load_store(), STORE_KEY: bool(flag)})


def restore() -> None:
    """Re-install the hook when the IDB had the view enabled (call after the database opens)."""
    if _stored():
        install()


def refresh_views() -> None:
    """Re-decompile the open pseudocode view so the toggle shows immediately."""
    from src.ida import hexrays_views

    hexrays_views.refresh_all()


def toggle() -> None:
    """Action: switch the closure call view on/off (persisted in the IDB)."""
    if is_installed():
        uninstall()
        _store(False)
        log.info("closure call view: OFF")
    elif install():
        _store(True)
        log.info("closure call view: ON")
    refresh_views()


__all__ = ["install", "uninstall", "is_installed", "toggle", "restore", "rewrite_cfunc"]
