"""OCaml 5 effect handlers in Hex-Rays pseudocode (Phase 2 / S5).

``hxe_maturity == CMAT_FINAL`` (*ctree*, displayed text only; comments go through ``src.ida.hx_cmts``, N14).
Every rewrite is a call of a helper, so the ctree stays valid, and only happens when the plumbing it removes is
*provably* plumbing (a single-use local, a statement in the same block)::

    v1 = CAML_ALLOC(2, Cont_tag); *v1 = 1; v1[1] = 1;          // the continuation the performer allocates
    v2 = CAML_ALLOC(2, 0); *v2 = camlS16.Put; v2[1] = a0;      // the effect value
    caml_perform(v2, v1);                         ==>  PERFORM(Put(a0));
    caml_perform(camlS16.Get, v1);                ==>  PERFORM(Get());

    caml_reperform(a0, a1, a2);                   ==>  REPERFORM(a0, a1);          // a2 = last_fiber, forwarded

    camlStdlib__Effect_continue_447(k, v)         ==>  CONTINUE(k, v)               // Stdlib wrappers, by name
    camlStdlib__Effect_discontinue_452(k, v2)     ==>  DISCONTINUE(k, Aborted(why))
    camlStdlib__Effect_match_with_502(f, x, h)    ==>  MATCH_WITH(f, x, h)          // retc / exnc / effc named in a comment
    camlStdlib__Effect_try_with_516(f, x, h)      ==>  TRY_WITH(f, x, h)

    v1 = Field(k, 1); v2 = caml_continuation_use_noexc(k);                          // flambda inlines the wrappers
    caml_resume(v2, <fun x -> x>, v, v1);         ==>  CONTINUE(k, v)               // <fun e -> raise e>: DISCONTINUE
    v3 = caml_alloc_stack(retc, exnc, effc);
    caml_runstack(v3, f, x);                      ==>  MATCH_WITH(f, x, HANDLER(retc, exnc, effc))
                                                       // identity retc + raising exnc: TRY_WITH(f, x, HANDLER(effc))

The constructor of an effect (and of the exception handed to ``discontinue``) is named like the exception view
names them: effects are extensible-variant constructors, the same ``Object_tag`` blocks (``src.modules.hexrays_exn``
``exn_of`` / ``src.core.exceptions``). A function that does not match is left unchanged; every exception is logged
and swallowed (contract C4). Toggle ``Edit/Camleon/Views/Toggle effects view`` (persisted under ``"effects_view"``,
default ON through Identify All Units); API ``install() / uninstall() / is_installed() / toggle() / restore() /
enable()``. The result is pseudocode, not compilable C.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ida_funcs
import ida_hexrays
import ida_idaapi
import ida_loader
import ida_name
import ida_nalt
import ida_typeinf
import idautils

from src.core import abi
from src.core import effects as eff
from src.core import patterns as pat
from src.core.init_view import binding_of
from src.core.mangling import parse_symbol
from src.ida import ctree, hx_cmts, hxorder, log
from src.ida import insn as ida_insn
from src.ida.reader import IdaReader
from src.modules import hexrays_exn as hx
from src.modules import program

STORE_KEY = "effects_view"
OWNER = "effects"  # the ``hx_cmts`` owner of every comment this pass writes
H_ALLOC = "CAML_ALLOC"
H_HANDLER = "HANDLER"
# helper -> index of its handler-record argument (``Stdlib.Effect`` signatures; shallow ones take the record last)
_HANDLER_ARG = {"MATCH_WITH": 2, "TRY_WITH": 2, "CONTINUE_WITH": 2, "DISCONTINUE_WITH": 2}
_CURRY3 = "caml_curry3"  # flambda wraps the user's ``effc`` in a 3-argument closure (env: wrapper code, effc)

_hooks: _EffectHooks | None = None
_reader: IdaReader | None = None
_profile: list = []  # [(db key, Profile)]
_wrapper_cache: dict[str, str | None] = {}  # callee name -> helper of a Stdlib.Effect function
_kind_cache: dict[int, str] = {}  # code ea -> "identity" | "raise" | "other"
_effc: set[int] = set()  # code of every closure proven to be the ``effc`` of a handler record (L1)
EFF_ID, EFF_ARG = "Eff_id", "Eff_arg"  # what ``Exn_id`` / ``Exn_arg`` read in an ``effc``
_MAX_SITES = 300  # handler-building functions decompiled when the view is installed


# --- environment ------------------------------------------------------------------------------------
def _rd() -> IdaReader:
    global _reader
    if _reader is None:
        _reader = IdaReader()
    return _reader


def _get_profile() -> abi.Profile:
    key = (ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "", ida_nalt.retrieve_input_file_md5().hex())
    if not _profile or _profile[0][0] != key:
        from src.modules import symbol  # local: keeps the module importable without symbol

        _profile[:] = [(key, symbol.detect_idb_profile())]
    return _profile[0][1]


def is_effc(code_ea: int) -> bool:
    """The function at ``code_ea`` is the ``effc`` of a handler record seen in a decompiled function."""
    return code_ea in _effc


def _reset_caches() -> None:
    _wrapper_cache.clear()
    _kind_cache.clear()
    _profile.clear()


def _wrapper_of(name: str) -> str | None:
    """The helper a call of ``name`` is shown as when it is a ``Stdlib.Effect`` function."""
    if name not in _wrapper_cache:
        helper = None
        if name.startswith("camlStdlib__Effect"):
            unit, binding = binding_of(name, _get_profile().symbol_sep)
            helper = eff.wrapper_helper(unit, binding)
        _wrapper_cache[name] = helper
    return _wrapper_cache[name]


def _code_kind(code_ea: int) -> str:
    """``identity`` / ``raise`` / ``other`` for the code of a closure (``fun x -> x`` / ``fun e -> raise e``)."""
    if code_ea not in _kind_cache:
        kind = "other"
        f = ida_funcs.get_func(code_ea)
        if f is not None and f.start_ea == code_ea:
            insns, names = ida_insn.decode_with_names(code_ea)
            kind = eff.closure_code_kind(insns, names)
        _kind_cache[code_ea] = kind
    return _kind_cache[code_ea]


def _display_symbol(raw: str) -> str:
    """``camlS16.fun_586`` -> ``S16.fun_586`` (the stamp is kept: anonymous functions differ only by it)."""
    sym = parse_symbol(raw, prefer_sep=_get_profile().symbol_sep)
    if sym.unit and sym.name:
        return f"{sym.unit}.{sym.name}" + (f"_{sym.stamp}" if sym.stamp is not None else "")
    return raw


# --- ctree helpers ----------------------------------------------------------------------------------
_strip = hx._strip
_copy = hx._copy
_num = hx._num
_var_idx = hx._var_idx
_make_call = hx._make_call
_callee_name = hx._callee_name


def _value_t() -> ida_typeinf.tinfo_t:
    return hx._tinfo("value;")


def _obj_ea(e: ida_hexrays.cexpr_t) -> tuple[int, bool] | None:
    """``(ea, address_taken)`` of ``sym`` / ``&sym`` (casts looked through)."""
    s = _strip(e)
    if s.op == ida_hexrays.cot_obj:
        return s.obj_ea, False
    if s.op == ida_hexrays.cot_ref and _strip(s.x).op == ida_hexrays.cot_obj:
        return _strip(s.x).obj_ea, True
    return None


@dataclass(slots=True)
class _Alloc:
    """``v = CAML_ALLOC(n, tag); *v = a; v[1] = b ...`` -- the statements of one block, at ``idx .. idx + n``."""

    var: int
    blk: int  # index into _Pass.blocks
    idx: int
    n: int
    tag: int
    stores: dict[int, ida_hexrays.cexpr_t]

    @property
    def end(self) -> int:
        return self.idx + self.n


@dataclass(slots=True)
class _Ctx:
    """The statement being rewritten: its block, position, and the statements to drop afterwards."""

    blk: int
    i: int
    ea: int
    dead: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _Stats:
    performs: int = 0
    reperforms: int = 0
    resumes: int = 0
    handlers: int = 0
    wrappers: int = 0
    comments: int = 0

    @property
    def total(self) -> int:
        return self.performs + self.reperforms + self.resumes + self.handlers + self.wrappers + self.comments


class _Pass:
    """One decompiled function."""

    def __init__(self, cfunc: ida_hexrays.cfunc_t) -> None:
        self.cfunc = cfunc
        self.own = hx._own_unit(cfunc.entry_ea)
        self.version = _get_profile().version
        self.stats = _Stats()
        self.blocks: list[ida_hexrays.cblock_t] = []
        self.items: list[list[ida_hexrays.cinsn_t]] = []
        self.counts: dict[int, int] = {}
        self.allocs: dict[int, _Alloc | None] = {}  # var -> its only allocation (None: ambiguous)
        self.used = False

    # -- discovery -----------------------------------------------------------------------------------
    def discover(self) -> bool:
        me = self

        class _Find(ida_hexrays.ctree_visitor_t):
            def __init__(self) -> None:
                super().__init__(ida_hexrays.CV_FAST)

            def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
                if ins.op == ida_hexrays.cit_block:
                    me.blocks.append(ins.cblock)
                return 0

            def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
                if e.op == ida_hexrays.cot_var:
                    me.counts[e.v.idx] = me.counts.get(e.v.idx, 0) + 1
                elif e.op == ida_hexrays.cot_call:
                    name = _callee_name(e)
                    if name in eff.RUNTIME_ENTRIES or _wrapper_of(name) is not None:
                        me.used = True
                return 0

        _Find().apply_to(self.cfunc.body, None)
        if not self.used:
            return False
        self.items = [list(b) for b in self.blocks]
        for bi in range(len(self.blocks)):
            self._scan_allocs(bi)
        return True

    def _scan_allocs(self, bi: int) -> None:
        items = self.items[bi]
        for i, st in enumerate(items):
            got = self._alloc_head(st)
            if got is None:
                continue
            var, n, tag = got
            stores: dict[int, ida_hexrays.cexpr_t] = {}
            j = i + 1
            while j < len(items) and len(stores) < n:
                s = self._store_of(items[j], var)
                if s is None or s[0] in stores or not 0 <= s[0] < n:
                    break
                stores[s[0]] = s[1]
                j += 1
            if var in self.allocs:
                self.allocs[var] = None  # assigned twice: ambiguous
            elif len(stores) == n:
                self.allocs[var] = _Alloc(var, bi, i, n, tag, stores)
            else:
                self.allocs[var] = None

    @staticmethod
    def _store_of(st: ida_hexrays.cinsn_t, var: int) -> tuple[int, ida_hexrays.cexpr_t] | None:
        """``(field, value)`` of a statement ``*v = x`` / ``v[k] = x`` / ``Field(v, k) = x`` (any spelling)."""
        if st.op != ida_hexrays.cit_expr or st.cexpr.op != ida_hexrays.cot_asg:
            return None
        fld = hx.exn_field(st.cexpr.x)
        if fld is None or _var_idx(fld[0]) != var:
            return None
        return fld[1], st.cexpr.y

    @staticmethod
    def _alloc_head(st: ida_hexrays.cinsn_t) -> tuple[int, int, int] | None:
        """``(var, wosize, tag)`` of ``v = CAML_ALLOC(n, tag)``."""
        if st.op != ida_hexrays.cit_expr or st.cexpr.op != ida_hexrays.cot_asg:
            return None
        v = _var_idx(st.cexpr.x)
        rhs = _strip(st.cexpr.y)
        if v is None or rhs.op != ida_hexrays.cot_call or _callee_name(rhs) != H_ALLOC or rhs.a.size() != 2:
            return None
        n, tag = _strip(rhs.a[0]), _strip(rhs.a[1])
        if n.op != ida_hexrays.cot_num or tag.op != ida_hexrays.cot_num or int(n.numval()) < 1:
            return None
        return v, int(n.numval()), int(tag.numval())

    # -- driving ---------------------------------------------------------------------------------------
    def run(self) -> None:
        for bi, blk in enumerate(self.blocks):
            dead: set[int] = set()
            for i, st in enumerate(self.items[bi]):
                root = (
                    st.cexpr if st.op == ida_hexrays.cit_expr
                    else st.creturn.expr if st.op == ida_hexrays.cit_return else None
                )  # fmt: skip
                if root is None:
                    continue
                ctx = _Ctx(bi, i, st.ea, dead)
                try:
                    self._rewrite_root(root, ctx)
                except Exception as exc:  # never raise into Hex-Rays
                    log.error(f"effects view: {type(exc).__name__}: {exc} (statement left unchanged)")
            for idx in sorted(dead):
                if not blk.remove(self.items[bi][idx]):
                    log.debug("effects view: could not drop a statement")
        try:  # calls outside statement roots (conditions ...): the rewrites that need no neighbours
            self._rewrite_root(self.cfunc.body, None)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"effects view: {type(exc).__name__}: {exc} (expressions left unchanged)")

    def _rewrite_root(self, root, ctx: _Ctx | None) -> None:  # noqa: ANN001 - cexpr_t | cinsn_t
        me = self

        class _Rw(ida_hexrays.ctree_visitor_t):
            def __init__(self) -> None:
                super().__init__(ida_hexrays.CV_FAST)

            def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
                if e.op != ida_hexrays.cot_call:
                    return 0
                try:
                    new = me._call(e, ctx)
                except Exception as exc:  # never raise into Hex-Rays
                    log.error(f"effects view: {type(exc).__name__}: {exc} (call left unchanged)")
                    return 0
                if new is not None:
                    ctree.replace(e, new)
                return 0

        if isinstance(root, ida_hexrays.cexpr_t):
            _Rw().apply_to_exprs(root, None)
        else:
            _Rw().apply_to(root, None)

    def _call(self, e: ida_hexrays.cexpr_t, ctx: _Ctx | None) -> ida_hexrays.cexpr_t | None:
        name = _callee_name(e)
        if name == eff.PERFORM:
            return self._perform(e, ctx)
        if name == eff.REPERFORM:
            return self._reperform(e)
        if name == eff.RESUME:
            return self._resume(e, ctx)
        if name == eff.RUNSTACK:
            return self._runstack(e, ctx)
        helper = _wrapper_of(name) if name.startswith("camlStdlib__Effect") else None
        if helper is not None:
            return self._wrapper(e, helper, ctx)
        return None

    # -- locals defined by a statement of the same block ---------------------------------------------------
    def _def_of(self, var: int, ctx: _Ctx) -> tuple[int, ida_hexrays.cexpr_t] | None:
        """``(index, rhs)`` of the one statement ``var = rhs`` before the current one, ``var`` used only there and here."""
        if self.counts.get(var, 0) != 2:
            return None
        for j in range(ctx.i - 1, -1, -1):
            st = self.items[ctx.blk][j]
            if st.op == ida_hexrays.cit_expr and st.cexpr.op == ida_hexrays.cot_asg and _var_idx(st.cexpr.x) == var:
                return None if st.label_num >= 0 or j in ctx.dead else (j, st.cexpr.y)
        return None

    def _alloc_before(self, var: int, ctx: _Ctx, tag: int | None = None) -> _Alloc | None:
        """The allocation of ``var`` in the current block, before the current statement, used by nothing else."""
        a = self.allocs.get(var)
        if a is None or a.blk != ctx.blk or a.end >= ctx.i or (tag is not None and a.tag != tag):
            return None
        if self.counts.get(var, 0) != a.n + 2:  # the allocation, n stores and the single use
            return None
        if any(self.items[a.blk][k].label_num >= 0 for k in range(a.idx, a.end + 1)):
            return None  # a goto target inside: the group cannot be dropped
        if any(k in ctx.dead for k in range(a.idx, a.end + 1)):
            return None
        return a

    def _drop(self, ctx: _Ctx, idxs, var: int) -> None:  # noqa: ANN001
        ctx.dead.update(idxs)
        self.cfunc.get_lvars()[var].clear_used()  # no longer mentioned: hide its declaration

    # -- arguments --------------------------------------------------------------------------------------------
    def _arg(self, e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
        """An argument of a folded constructor: string literal, or the OCaml int of a tagged constant (``Ask(2)``,
        like the static values of the exception view)."""
        s = _strip(e)
        if s.op == ida_hexrays.cot_num and int(s.numval()) & 1:
            return _num(int(s.numval()) >> 1, e.ea)
        lit = hx._string_literal(e)
        return lit if lit is not None else _copy(e)

    def _ctor_value(self, arg: ida_hexrays.cexpr_t, ctx: _Ctx | None, reserve: set[int]) -> ida_hexrays.cexpr_t:
        """The value of an effect / exception argument: ``Put(a0)``, ``Get()``, ``Abort("x")`` when its
        construction is right before the statement (``reserve``: statements about to be dropped), else a copy."""
        s = _strip(arg)
        var = _var_idx(s)
        if var is not None and ctx is not None:
            a = self._alloc_before(var, ctx, tag=0)
            if a is not None and self._adjacent(a, ctx, reserve):
                head = _strip(a.stores[0])
                ref = hx.exn_of(head) if head.op != ida_hexrays.cot_var else None  # (locals of hx are per function)
                if ref is not None:
                    args = [self._arg(a.stores[k]) for k in range(1, a.n)]
                    self._drop(ctx, range(a.idx, a.end + 1), var)
                    return _make_call(arg.type, ref.display(self.own), args, arg.ea)
            return _copy(arg)
        folded = hx._static_value(arg, self.own)
        if folded is not None:
            return folded
        ref = hx.exn_of(arg) if var is None else None
        if ref is not None:
            return _make_call(arg.type, ref.display(self.own), [], arg.ea)
        return _copy(arg)

    def _adjacent(self, a: _Alloc, ctx: _Ctx, reserve: set[int]) -> bool:
        """Is everything between the allocation group and the statement dropped anyway?"""
        return all(k in ctx.dead or k in reserve for k in range(a.end + 1, ctx.i))

    # -- perform ------------------------------------------------------------------------------------------------
    def _perform(self, e: ida_hexrays.cexpr_t, ctx: _Ctx | None) -> ida_hexrays.cexpr_t | None:
        if ctx is None or e.a.size() != 2:
            return None
        cvar = _var_idx(e.a[1])
        cont = self._alloc_before(cvar, ctx, tag=abi.Tag.CONT) if cvar is not None else None
        if cont is None or not all(_strip(x).op == ida_hexrays.cot_num for x in cont.stores.values()):
            return None
        reserve = set(range(cont.idx, cont.end + 1))
        value = self._ctor_value(e.a[0], ctx, reserve)
        self._drop(ctx, reserve, cvar)
        self.stats.performs += 1
        return _make_call(e.type, eff.H_PERFORM, [value], e.ea)

    def _reperform(self, e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t | None:
        if e.a.size() != 3:
            return None
        args = [_copy(e.a[0]), _copy(e.a[1])]
        if not self._is_third_param(e.a[2]):  # not the ``last_fiber`` the runtime handed to ``effc``
            args.append(_copy(e.a[2]))
        self.stats.reperforms += 1
        return _make_call(e.type, eff.H_REPERFORM, args, e.ea)

    def _is_third_param(self, e: ida_hexrays.cexpr_t) -> bool:
        v = _var_idx(e)
        if v is None:
            return False
        argidx = list(self.cfunc.argidx)
        return len(argidx) > 2 and argidx[2] == v

    # -- resume -------------------------------------------------------------------------------------------------
    def _source(self, e: ida_hexrays.cexpr_t, ctx: _Ctx):  # noqa: ANN202
        """``(call, drop)`` of the fiber argument of ``caml_resume``: the ``use_noexc`` call, inline or through a
        single-use local; ``drop`` is the statement index of that local (``None`` when inline)."""
        s = _strip(e)
        var = _var_idx(s)
        drop = None
        if var is not None:
            got = self._def_of(var, ctx)
            if got is None:
                return None
            drop, rhs = got
            s = _strip(rhs)
        if s.op != ida_hexrays.cot_call or _callee_name(s) not in (eff.USE_CONT, eff.USE_CONT_UPDATE):
            return None
        return s, drop, var

    def _resume(self, e: ida_hexrays.cexpr_t, ctx: _Ctx | None) -> ida_hexrays.cexpr_t | None:
        if ctx is None or e.a.size() < 3:
            return None
        src = self._source(e.a[0], ctx)
        if src is None:
            return None
        use, drop, svar = src
        shallow = _callee_name(use) == eff.USE_CONT_UPDATE
        if use.a.size() != (4 if shallow else 1):
            return None
        k = _strip(use.a[0])
        kvar = _var_idx(k)
        if kvar is None:
            return None
        kill: dict[int, int] = {}  # statement index -> its local
        if drop is not None:
            kill[drop] = svar
        if abi.resume_takes_last_fiber(self.version):  # the 4th argument must be ``Field(k, 1)``
            last = self._last_fiber(e, kvar, ctx)
            if last is None:
                return None
            if last[0] is not None:
                kill[last[0]] = last[1]
        kind = self._fn_kind(e.a[1])
        value = _copy(e.a[2])
        if kind == "raise":
            value = self._ctor_value(e.a[2], ctx, set(kill))
        parts = eff.HandlerParts()
        handler = None
        if shallow:
            handler = _make_call(_value_t(), H_HANDLER, [_copy(use.a[i]) for i in (1, 2, 3)], e.ea)
            parts = eff.HandlerParts(
                self._fn_name(use.a[1]), self._fn_name(use.a[2]), self._fn_name(self._user_effc(use.a[3]))
            )
        helper, args = eff.resume_view_args(
            kind, shallow=shallow, continuation=_copy(k), fn=_copy(e.a[1]), value=value, handler=handler
        )
        for idx, var in kill.items():
            self._drop(ctx, [idx], var)
        if shallow:
            self._comment(ctx, helper, parts)
        self.stats.resumes += 1
        return _make_call(e.type, helper, list(args), e.ea)

    def _last_fiber(self, e: ida_hexrays.cexpr_t, kvar: int, ctx: _Ctx):  # noqa: ANN202
        """``(statement index | None, local | None)`` when argument 4 is ``Field(k, 1)``; ``None`` otherwise."""
        if e.a.size() < 4:
            return None
        s = _strip(e.a[3])
        var = _var_idx(s)
        drop = None
        if var is not None:
            got = self._def_of(var, ctx)
            if got is None:
                return None
            drop, s = got[0], _strip(got[1])
        fld = hx.exn_field(s)
        if fld is None or _var_idx(fld[0]) != kvar or fld[1] != abi.CONT_LAST_FIBER_FIELD:
            return None
        return drop, var

    # -- handlers ------------------------------------------------------------------------------------------------
    def _runstack(self, e: ida_hexrays.cexpr_t, ctx: _Ctx | None) -> ida_hexrays.cexpr_t | None:
        if ctx is None or e.a.size() != 3:
            return None
        var = _var_idx(e.a[0])
        got = self._def_of(var, ctx) if var is not None else None
        if got is None or got[0] != self._prev_live(ctx):  # the alloc_stack call is the statement before
            return None
        rhs = _strip(got[1])
        if rhs.op != ida_hexrays.cot_call or _callee_name(rhs) != eff.ALLOC_STACK or rhs.a.size() != 3:
            return None
        retc, exnc, effc = rhs.a[0], rhs.a[1], rhs.a[2]
        _note_effc(self._code_ea(self._user_effc(effc)))
        helper = eff.handler_helper(self._fn_kind(retc), self._fn_kind(exnc))
        parts = eff.HandlerParts(self._fn_name(retc), self._fn_name(exnc), self._fn_name(self._user_effc(effc)))
        if helper == "TRY_WITH":
            record = _make_call(_value_t(), H_HANDLER, [_copy(effc)], e.ea)
            parts = eff.HandlerParts(effc=parts.effc)
        else:
            record = _make_call(_value_t(), H_HANDLER, [_copy(retc), _copy(exnc), _copy(effc)], e.ea)
        self._drop(ctx, [got[0]], var)
        self._comment(ctx, helper, parts)
        self.stats.handlers += 1
        return _make_call(e.type, helper, [_copy(e.a[1]), _copy(e.a[2]), record], e.ea)

    def _prev_live(self, ctx: _Ctx) -> int:
        k = ctx.i - 1
        while k >= 0 and k in ctx.dead:
            k -= 1
        return k

    def _wrapper(self, e: ida_hexrays.cexpr_t, helper: str, ctx: _Ctx | None) -> ida_hexrays.cexpr_t:
        args = [_copy(a) for a in e.a]
        if helper in ("DISCONTINUE", "DISCONTINUE_WITH") and ctx is not None and e.a.size() >= 2:
            args[1] = self._ctor_value(e.a[1], ctx, set())
        if helper in _HANDLER_ARG and ctx is not None and e.a.size() > _HANDLER_ARG[helper]:
            fields = abi.TRY_HANDLER_FIELDS if helper == "TRY_WITH" else abi.EFFECT_HANDLER_FIELDS
            parts = self._record_parts(e.a[_HANDLER_ARG[helper]], fields)
            if parts is not None:
                self._comment(ctx, helper, parts)
        self.stats.wrappers += 1
        return _make_call(e.type, helper, args, e.ea)

    def _record_parts(self, rec: ida_hexrays.cexpr_t, fields: tuple[str, ...]) -> eff.HandlerParts | None:
        """The closures of a handler record (a block built just before, or a static one), by name."""
        var = _var_idx(rec)
        names: list[str | None] = []
        a = self.allocs.get(var) if var is not None else None
        if a is not None and a.tag == 0 and a.n == len(fields):
            names = [self._fn_name(a.stores[k]) for k in range(a.n)]
            if "effc" in fields:
                k = fields.index("effc")
                _note_effc(self._code_ea(self._user_effc(a.stores[k])))
        else:
            where = _obj_ea(rec)
            if where is None or not where[1]:
                return None
            for k, word in enumerate(eff.record_fields(_rd(), where[0], len(fields))):
                code = eff.closure_code(_rd(), word) if word is not None else None
                names.append(self._code_name(code))
                if fields[k] == "effc":
                    _note_effc(code)
        parts = dict(zip(fields, names, strict=True))
        got = eff.HandlerParts(**parts)
        return got if got.comment() else None

    # -- closures -------------------------------------------------------------------------------------------------
    def _code_ea(self, e: ida_hexrays.cexpr_t) -> int | None:
        """The code address of a closure expression, when it can be told."""
        s = _strip(e)
        var = _var_idx(s)
        if var is not None:
            a = self.allocs.get(var)
            if a is None or a.tag != abi.Tag.CLOSURE or a.n < 1:
                return None
            where = _obj_ea(a.stores[0])
            if where is not None and pat.norm_name(ida_name.get_name(where[0]) or "").startswith("caml_curry") and a.n > 2:
                where = _obj_ea(a.stores[2])  # arity > 1: word 0 is caml_curryN, the code follows closinfo
            return where[0] if where is not None else None
        where = _obj_ea(s)
        if where is None:
            return None
        ea, _ = where
        f = ida_funcs.get_func(ea)
        if f is not None and f.start_ea == ea:
            return ea  # the address of the code itself
        return eff.closure_code(_rd(), ea)  # a static closure block: its code pointer

    def _code_name(self, code: int | None) -> str | None:
        if code is None:
            return None
        raw = ida_name.get_name(code)
        return _display_symbol(pat.norm_name(raw)) if raw else None

    def _user_effc(self, e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
        """flambda wraps the user's ``effc`` in ``caml_curry3`` closure ``[wrapper code; user effc]``."""
        var = _var_idx(e)
        a = self.allocs.get(var) if var is not None else None
        if a is not None and a.tag == abi.Tag.CLOSURE and a.n >= 4:
            head = _obj_ea(a.stores[0])
            if head is not None and pat.norm_name(ida_name.get_name(head[0]) or "") == _CURRY3:
                return a.stores[3]
        return e

    def _fn_name(self, e: ida_hexrays.cexpr_t) -> str | None:
        return self._code_name(self._code_ea(e))

    def _fn_kind(self, e: ida_hexrays.cexpr_t) -> str:
        code = self._code_ea(e)
        return _code_kind(code) if code is not None else "other"

    # -- comments --------------------------------------------------------------------------------------------------
    def _comment(self, ctx: _Ctx, helper: str, parts: eff.HandlerParts) -> None:
        """``// MATCH_WITH handler: retc = f, effc = h`` on the statement; a ``return`` has no address of its own
        (Hex-Rays: ``BADADDR``), so the comment goes on the nearest statement before it that has one (the one
        that finishes building the handler record, in practice)."""
        text = parts.comment()
        if not text:
            return
        ea = ctx.ea
        k = ctx.i - 1
        while ea == ida_idaapi.BADADDR and k >= 0:
            ea = ida_idaapi.BADADDR if k in ctx.dead else self.items[ctx.blk][k].ea  # (dropped ones show nothing)
            k -= 1
        if hx_cmts.put(self.cfunc, ea, ida_hexrays.ITP_SEMI, f"{helper} handler: {text}", OWNER):
            self.stats.comments += 1


def _note_effc(code: int | None) -> None:
    if code is not None:
        _effc.add(code)


# --- the effect inside an ``effc`` (L1) ---------------------------------------------------------------------
class _Copies(ida_hexrays.ctree_visitor_t):
    """Variables assigned exactly once, from the first parameter."""

    def __init__(self, arg: int) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.arg = arg
        self.count: dict[int, int] = {}
        self.copies: set[int] = set()

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op == ida_hexrays.cot_asg and _strip(e.x).op == ida_hexrays.cot_var:
            v = _strip(e.x).v.idx
            self.count[v] = self.count.get(v, 0) + 1
            if _var_idx(e.y) == self.arg:
                self.copies.add(v)
        return 0


class _ExnReads(ida_hexrays.ctree_visitor_t):
    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.found: list[ida_hexrays.cexpr_t] = []

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op == ida_hexrays.cot_call and _callee_name(e) in (hx.EXN_ID, hx.EXN_ARG) and e.a.size() >= 1:
            self.found.append(e)
        return 0


def rename_effc(cfunc: ida_hexrays.cfunc_t) -> int:
    """``Exn_id(a0)`` / ``Exn_arg(a0, k)`` -> ``Eff_id(a0)`` / ``Eff_arg(a0, k)`` in a function proven to be the
    ``effc`` of a handler record: its first parameter is the effect, not an exception. Verified, rolled back."""
    if not cfunc.argidx:
        return 0
    arg = cfunc.argidx[0]
    c = _Copies(arg)
    c.apply_to(cfunc.body, None)
    mine = {arg} | {v for v in c.copies if c.count.get(v) == 1}
    r = _ExnReads()
    r.apply_to(cfunc.body, None)
    journal: list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]] = []
    try:
        for e in r.found:
            if _var_idx(e.a[0]) not in mine:
                continue
            name = EFF_ID if _callee_name(e) == hx.EXN_ID else EFF_ARG
            new = _make_call(e.type, name, [_copy(a) for a in e.a], e.ea)
            ctree.replace(e, new)
            journal.append((e, new))
        if journal:
            cfunc.verify(ida_hexrays.ALLOW_UNUSED_LABELS, True)
    except Exception as exc:  # noqa: BLE001 - keep Exn_id / Exn_arg
        log.debug(f"effects view: effc reads kept as Exn_*: {type(exc).__name__}: {exc} (0x{cfunc.entry_ea:X})")
        while journal:
            dst, old = journal.pop()
            ctree.replace(dst, old)
        return 0
    return len(journal)


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Rewrite one decompiled function in place; returns the number of changes made."""
    n = 0
    if cfunc.entry_ea in _effc:
        try:
            n += rename_effc(cfunc)
        except Exception as exc:  # noqa: BLE001
            log.error(f"effects view (effc): {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
    p = _Pass(cfunc)
    if not p.discover():
        return n
    p.run()
    return n + p.stats.total


def _site_functions() -> list[int]:
    """Functions that build a handler record: callers of the ``Stdlib.Effect`` handler wrappers and of the
    runtime's ``caml_alloc_stack`` / ``caml_runstack`` (flambda inlines the wrappers)."""
    targets: list[int] = []
    for ea, name in idautils.Names():
        if name.startswith("camlStdlib__Effect"):
            if _wrapper_of(name) in _HANDLER_ARG:
                targets.append(ea)
        elif pat.norm_name(name) in (eff.ALLOC_STACK, eff.RUNSTACK):
            targets.append(ea)
    sites: dict[int, None] = {}
    for t in targets:
        for x in idautils.XrefsTo(t, 0):
            f = ida_funcs.get_func(x.frm)
            if f is not None and not (ida_name.get_name(f.start_ea) or "").startswith("camlStdlib__Effect"):
                sites[f.start_ea] = None
    return list(sites)[:_MAX_SITES]


def scan_handlers() -> int:
    """Decompile the handler-building functions so that every ``effc`` is known (outside Hex-Rays callbacks:
    ``install`` runs from an action or when the database opens). Returns how many effc closures are known."""
    for ea in _site_functions():
        try:
            ida_hexrays.decompile(ea)
        except Exception as exc:  # noqa: BLE001 - a function that does not decompile has no handler to read
            log.debug(f"effects view: handler scan skipped 0x{ea:X}: {type(exc).__name__}: {exc}")
    return len(_effc)


class _EffectHooks(ida_hexrays.Hexrays_Hooks):
    def maturity(self, cfunc: ida_hexrays.cfunc_t, new_maturity: int) -> int:
        if new_maturity != ida_hexrays.CMAT_FINAL:
            return 0
        try:
            rewrite_cfunc(cfunc)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"effects view: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0


# --- public API -------------------------------------------------------------------------------------------
def is_installed() -> bool:
    return _hooks is not None


def install() -> bool:
    """Hook Hex-Rays (idempotent: every call unhooks and hooks anew from a clean state)."""
    global _hooks
    if _hooks is not None:
        hxorder.detach("effects")
        _hooks = None
    _effc.clear()
    _reset_caches()
    hx._reset_caches()  # the constructor lookup is the exception view's: start it from the current analysis
    if not ida_hexrays.init_hexrays_plugin():
        log.warn("effects view: Hex-Rays is not available")
        return False
    hx_cmts.install()
    _hooks = _EffectHooks()
    if not hxorder.attach("effects", _hooks):
        _hooks = None
        return False
    try:
        scan_handlers()
    except Exception as exc:  # noqa: BLE001
        log.debug(f"effects view: handler scan failed: {type(exc).__name__}: {exc}")
    return True


def uninstall() -> None:
    global _hooks
    if _hooks is not None:
        hxorder.detach("effects")
        _hooks = None
    _effc.clear()
    _reset_caches()
    hx._reset_caches()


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
    """Action: switch the effects view on/off (persisted in the IDB)."""
    if is_installed():
        uninstall()
        _store(False)
        log.info("effects view: OFF")
    elif install():
        _store(True)
        log.info("effects view: ON")
    refresh_views()


def enable() -> bool:
    """Turn the view on and remember it (called by Identify All Units)."""
    if not install():
        return False
    _store(True)
    log.info("effects view: on")
    return True


__all__ = ["install", "uninstall", "is_installed", "toggle", "restore", "enable", "rewrite_cfunc", "is_effc"]
