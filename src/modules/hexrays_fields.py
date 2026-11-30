"""Block fields as ``Field(x, i)`` in Hex-Rays pseudocode, loads and stores (Phase 2 / S7).

Hex-Rays prints the fields of an OCaml block as raw memory::

    *(_QWORD *)(counter + 16)  = ...            camlS09_nested.field_0->...
    *(_QWORD *)a0 = ml_add(*(_QWORD *)a0, a1);  v1[1] += ...

This pass shows the word index of a block access the way the OCaml runtime names it
(``Field(v, i)`` = ``((value *)v)[i]``), for loads *and* stores::

    Field(counter, 2)
    Field(a0, 0) = ml_add(Field(a0, 0), a1);    Field(v1, 1) += ...

Rewritten (displayed text only, like the other views): ``*(T *)(b + 8*i)``, ``*(T *)b`` and
``b[i]`` where ``T`` is one machine word, ``i >= 0`` is a constant and ``b`` is a ``value`` or a
pointer to words (not a struct pointer: typed environments, ``Caml_state`` and module blocks keep
their member names). Left alone:

* the callee load of a closure call (``*f`` before ``APPLY``): the closure view recognises it;
* stores into a block that was just allocated (``v = CAML_ALLOC(n, tag); v[k] = ...``): they are
  the initialisation the clean view and the closure view recognise;
* anything with a variable index (the int view's ``Field(a, Long_val(i))``).

Record field *names* are not in the binary and are not invented: ``Field(cell, 1)`` is the honest
spelling. Toggle ``Edit/Camleon/Toggle block field view`` (store key ``"field_view"``); API
``install() / uninstall() / is_installed() / toggle() / restore() / enable()``.
"""

from __future__ import annotations

import ida_hexrays
import ida_typeinf

from src.core import abi
from src.ida import hxorder
from src.ida import ctree, log
from src.modules import program

STORE_KEY = "field_view"
FIELD = "Field"
OP_VAL = "Op_val"
ALLOC_HELPER = "CAML_ALLOC"  # pseudo-call of the clean view (hexrays_gc)
_MAX_INDEX = 1 << 16

_hooks: _FieldHooks | None = None


# --- ctree helpers ------------------------------------------------------------------------------
def _strip(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    while e.op == ida_hexrays.cot_cast:
        e = e.x
    return e


def _word_like(t: ida_typeinf.tinfo_t) -> bool:
    """A ``value`` / 8-byte integer, or a pointer to such words (never a struct pointer)."""
    if t.empty():
        return False
    if t.is_ptr():
        p = t.get_pointed_object()
        return p.get_size() == abi.WORD_SIZE and (p.is_integral() or p.is_ptr())
    return t.is_integral() and t.get_size() == abi.WORD_SIZE


def _is_word(t: ida_typeinf.tinfo_t) -> bool:
    return not t.empty() and t.get_size() == abi.WORD_SIZE and (t.is_integral() or t.is_ptr())


def _num(e: ida_hexrays.cexpr_t) -> int | None:
    e = _strip(e)
    return int(e.numval()) if e.op == ida_hexrays.cot_num else None


def field_access(e: ida_hexrays.cexpr_t) -> tuple[ida_hexrays.cexpr_t, int] | None:
    """``(base, i)`` when ``e`` is a one-word access to word ``i`` of the block ``base``."""
    if e.op not in (ida_hexrays.cot_ptr, ida_hexrays.cot_idx) or not _is_word(e.type):
        return None
    if e.op == ida_hexrays.cot_idx:
        base, k = _strip(e.x), _num(e.y)
        if k is None or not 0 <= k < _MAX_INDEX or not base.type.is_ptr() or not _word_like(base.type):
            return None
        return base, k
    p = _strip(e.x)
    if p.op == ida_hexrays.cot_add:
        c = _num(p.y)
        base = _strip(p.x)
        if c is None or c < 0:
            return None
        if base.type.is_ptr():  # pointer arithmetic: the constant counts elements
            if not _word_like(base.type):
                return None
            return base, c
        if c % abi.WORD_SIZE or c // abi.WORD_SIZE >= _MAX_INDEX or not _word_like(base.type):
            return None
        return base, c // abi.WORD_SIZE
    if p.op in (ida_hexrays.cot_var, ida_hexrays.cot_obj, ida_hexrays.cot_memptr, ida_hexrays.cot_memref):
        return (p, 0) if _word_like(p.type) else None
    return None


# --- the rewriting visitor ------------------------------------------------------------------------
_ASSIGN_OPS = frozenset(
    {
        ida_hexrays.cot_asg, ida_hexrays.cot_asgadd, ida_hexrays.cot_asgsub, ida_hexrays.cot_asgmul,
        ida_hexrays.cot_asgsshr, ida_hexrays.cot_asgushr, ida_hexrays.cot_asgshl,
        ida_hexrays.cot_asgbor, ida_hexrays.cot_asgxor, ida_hexrays.cot_asgband,
        ida_hexrays.cot_postinc, ida_hexrays.cot_postdec, ida_hexrays.cot_preinc,
        ida_hexrays.cot_predec,
    }
)  # fmt: skip


class _AllocVars(ida_hexrays.ctree_visitor_t):
    """Variables assigned the result of ``CAML_ALLOC``: their stores are initialisations."""

    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.vars: set[int] = set()

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op == ida_hexrays.cot_asg and e.x.op == ida_hexrays.cot_var:
            y = _strip(e.y)
            if y.op == ida_hexrays.cot_call and y.x.op == ida_hexrays.cot_helper and y.x.helper == ALLOC_HELPER:
                self.vars.add(e.x.v.idx)
        return 0


_LEAVES = frozenset({
    ida_hexrays.cot_var, ida_hexrays.cot_obj, ida_hexrays.cot_memptr, ida_hexrays.cot_memref,
})  # fmt: skip
_MAX_CHAIN = 8


def field_chain(e: ida_hexrays.cexpr_t) -> tuple[ida_hexrays.cexpr_t, list[int]] | None:
    """``(leaf, [i, j, ...])`` when ``e`` is ``Field(Field(leaf, i), j)...`` spelled as raw loads.

    ``leaf`` is a plain variable / global / struct member (a subtree without helper calls, which
    can be copied safely); the indexes run from the innermost access to ``e``.
    """
    path: list[int] = []
    cur = e
    while len(path) < _MAX_CHAIN:
        acc = field_access(cur)
        if acc is None:
            return None
        base, idx = acc
        path.append(idx)
        if base.op in _LEAVES:
            path.reverse()
            return base, path
        cur = base
    return None


def _num_expr(value: int, ea: int) -> ida_hexrays.cexpr_t:
    n = ida_hexrays.cexpr_t()
    n.op = ida_hexrays.cot_num
    c = ida_hexrays.cnumber_t(0)
    c._value = value
    n.n = c
    n.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT32)
    n.ea = ea
    return n


class _Rewriter(ida_hexrays.ctree_visitor_t):
    """Pre-order, in place: a chain of raw loads becomes one ``Field(leaf, i, j, ...)`` call.

    (Replacing accesses *inside* the arguments of a helper that was just built corrupted the
    decompiler's heap, so a chain is turned into a single helper with an index path instead of
    nested ``Field(Field(...))`` calls; only plain leaves are ever copied into arguments.)
    """

    def __init__(self, fresh: set[int], cfunc: ida_hexrays.cfunc_t) -> None:
        super().__init__(ida_hexrays.CV_PARENTS)
        self.fresh = fresh
        self.cfunc = cfunc
        self.count = 0

    def _callee_position(self, e: ida_hexrays.cexpr_t) -> bool:
        """Is ``e`` (or a cast of it) the function operand of a call?"""
        child = e
        for i in range(self.parents.size() - 1, -1, -1):
            it = self.parents[i]
            if it is None or not it.is_expr():
                return False
            p = it.cexpr
            if p.op == ida_hexrays.cot_cast:
                child = p
                continue
            return p.op == ida_hexrays.cot_call and p.x.obj_id == child.obj_id
        return False

    def _lvalue(self, e: ida_hexrays.cexpr_t) -> bool:
        p = self.parent_expr()
        return p is not None and p.op in _ASSIGN_OPS and p.x.obj_id == e.obj_id

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op not in (ida_hexrays.cot_ptr, ida_hexrays.cot_idx):
            return 0
        try:
            chain = field_chain(e)
            if chain is None:
                return 0
            leaf, path = chain
            if leaf.op == ida_hexrays.cot_var and leaf.v.idx in self.fresh:
                return 0
            if len(path) == 1 and path[0] == 0 and self._callee_position(e):
                return 0
            if self._lvalue(e):
                if len(path) == 1:
                    self._replace_lvalue(e, leaf, path[0])
            else:
                self._replace(e, leaf, path)
        except Exception as exc:  # noqa: BLE001 - never raise into Hex-Rays
            log.error(f"field view: {type(exc).__name__}: {exc} (access left unchanged)")
        return 0

    def _args(self, leaf: ida_hexrays.cexpr_t, path: list[int], ea: int) -> ida_hexrays.carglist_t:
        args = ida_hexrays.carglist_t()
        a0 = ida_hexrays.carg_t()
        a0.assign(ida_hexrays.cexpr_t(leaf))
        args.push_back(a0)
        for i in path:
            n = ida_hexrays.carg_t()
            n.assign(_num_expr(i, ea))
            args.push_back(n)
        return args

    def _replace(self, e: ida_hexrays.cexpr_t, leaf: ida_hexrays.cexpr_t, path: list[int]) -> None:
        call = ida_hexrays.call_helper(e.type, self._args(leaf, path, e.ea), FIELD)
        call.ea = e.ea
        ctree.replace(e, call)
        self.count += 1

    def _replace_lvalue(self, e: ida_hexrays.cexpr_t, leaf: ida_hexrays.cexpr_t, idx: int) -> None:
        """A store target must stay an lvalue (a call or a helper token is refused by the
        decompiler: INTERR 50708/50723), so it becomes ``Op_val(leaf)[i]``, the OCaml C API's
        spelling of ``Field(leaf, i)`` as an lvalue (``Field(x, i)`` is ``Op_val(x)[i]``)."""
        ptr_t = ida_typeinf.tinfo_t()
        ptr_t.create_ptr(e.type)
        op_val = ida_hexrays.call_helper(ptr_t, self._args(leaf, [], e.ea), OP_VAL)
        op_val.ea = e.ea
        new = ida_hexrays.cexpr_t(ida_hexrays.cot_idx, op_val, _num_expr(idx, e.ea))
        new.type = e.type
        new.ea = e.ea
        ctree.replace(e, new)
        self.count += 1


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Rewrite one decompiled function in place; returns the number of rewritten accesses."""
    allocs = _AllocVars()
    allocs.apply_to(cfunc.body, None)
    rw = _Rewriter(allocs.vars, cfunc)
    rw.apply_to(cfunc.body, None)
    return rw.count


# --- the hooks --------------------------------------------------------------------------------------
class _FieldHooks(ida_hexrays.Hexrays_Hooks):
    def maturity(self, cfunc: ida_hexrays.cfunc_t, new_maturity: int) -> int:
        if new_maturity != ida_hexrays.CMAT_FINAL:
            return 0
        try:
            rewrite_cfunc(cfunc)
        except Exception as exc:  # noqa: BLE001 - decompilation must never fail because of us
            log.error(f"field view: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0


# --- public API -------------------------------------------------------------------------------------
def is_installed() -> bool:
    return _hooks is not None


def install() -> bool:
    """Hook Hex-Rays (idempotent: every call unhooks and hooks anew)."""
    global _hooks
    if _hooks is not None:
        hxorder.detach("fields")
        _hooks = None
    if not ida_hexrays.init_hexrays_plugin():
        log.warn("field view: Hex-Rays is not available")
        return False
    _hooks = _FieldHooks()
    if not hxorder.attach("fields", _hooks):
        _hooks = None
        return False
    return True


def uninstall() -> None:
    global _hooks
    if _hooks is not None:
        hxorder.detach("fields")
        _hooks = None


def _stored() -> bool:
    return bool(program.load_store().get(STORE_KEY, False))


def _store(flag: bool) -> None:
    program.save_store({**program.load_store(), STORE_KEY: bool(flag)})


def restore() -> None:
    """Re-install the hook when the IDB had the view enabled (call after the database opens)."""
    if _stored():
        install()


def toggle() -> None:
    """Action: switch the block field view on/off (persisted in the IDB)."""
    if is_installed():
        uninstall()
        _store(False)
        log.info("block field view: OFF")
    elif install():
        _store(True)
        log.info("block field view: ON")
    from src.ida import hexrays_views

    hexrays_views.refresh_all()


def enable() -> bool:
    """Turn the view on and remember it (called by Identify All Units)."""
    if not install():
        return False
    _store(True)
    log.info("block field view: on")
    return True


__all__ = ["install", "uninstall", "is_installed", "toggle", "restore", "enable", "rewrite_cfunc"]
