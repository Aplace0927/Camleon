"""Immediates by meaning in Hex-Rays pseudocode: ``Val_false`` / ``Val_true`` / ``Val_unit`` (Phase 2 / S9).

``caml_string_equal(s, t) == 1`` reads as "equal" and is the opposite: ``1`` is ``Val_false``. The
words ``1`` and ``3`` are named only where the *type* is proven (:mod:`src.core.values`,
:mod:`src.core.retkind`), written through the number format of an IDA enum (``ocaml_imm``,
registered in ``config/types.toml``) at ``print_func``: no node is replaced, nothing is persisted::

    if ( caml_string_equal(a0, s) == 1 )    ->  if ( caml_string_equal(a0, s) == Val_false )
    if ( str_eq_274(a0, a1) != 1 )          ->  ... != Val_false      (an OCaml function returning a proven bool)
    return 1LL;   (a function whose other returns are bool results)   ->  return Val_false;
    v2 = caml_equal(a0, a1); if ( v2 == 3 ) ->  if ( v2 == Val_true )   (a local assigned only bool results)
    caml_ml_set_binary_mode(ch, 3)          ->  caml_ml_set_binary_mode(ch, Val_true)

What counts as proof (anything else keeps its number, ``x == 1`` of an unproven value is untouched):

* the result of a runtime primitive that returns ``Val_bool`` / ``Val_unit`` (``values.BOOL_PRIMS``,
  ``UNIT_PRIMS``, read from the runtime sources), or of an OCaml function every return of which is such a
  result, a tagged inline comparison, or the constant 1 / 3 (``retkind.classify``: decided from the
  instructions, so the text does not depend on which function was decompiled first);
* a local variable of which every assignment is one of those (constants 1 / 3 allowed, at least one
  assignment must be a proven result), never address-taken, not a parameter;
* a ``return`` of the constant in a function proven bool (1 / 3) or unit (1);
* an argument of a primitive with a bool parameter (``values.BOOL_PARAMS``).

A number node that shares its address with another number node is left alone (the format is keyed by
address. Structural helpers (``Val_bool(cmp)``, ``Val_not(x)``, ``== Val_long(k)`` on the result of a three-way
comparison primitive) are ctree changes at ``CMAT_FINAL`` with a journal and ``cfunc.verify`` like the match view's
``Val_long``. ``enabled = False`` (names) / ``structural = False`` switch the passes off (tests); every exception is
logged and swallowed.
"""

from __future__ import annotations

import ida_bytes
import ida_funcs
import ida_hexrays
import ida_name
import ida_typeinf

from src.core import abi, retkind, values
from src.core.patterns import norm_name
from src.core.values import Kind
from src.ida import insn as ida_insn
from src.ida import log, types
from src.modules import program, stdlib_names

_NF_FIXED, _NF_VALID = 0x01, 0x20  # hexrays.hpp number_format_t props
enabled = True  # the names (Val_false, ...)
structural = True  # the Val_bool / Val_not / Val_long(k) rewrites
_kinds: dict[int, Kind | None] = {}  # function start -> kind of its result (session cache)
_busy: list[int] = []
_model: list[object] = []  # the program model (loading it reads the store)
_MAX_CALL_DEPTH = 12


class OCamlImmEnum:
    """``enum ocaml_imm { Val_false = 1, Val_unit = 1, ..., Val_true = 3 }`` (config/types.toml)."""

    @classmethod
    def plugin_initialize(cls) -> bool:
        return types.ensure_enum(abi.IMM_ENUM_NAME, values.imm_members())


def forget() -> None:
    """Drop the cached function results (database or analysis changed)."""
    _kinds.clear()
    _busy.clear()
    _model.clear()


def _in_ocaml_code(ea: int) -> bool:
    """``ea`` is inside the code of a compilation unit (not the runtime, not libc)."""
    if not _model:
        _model.append(program.get_program_model())
    return _model[0].code_unit_of(ea) is not None  # type: ignore[attr-defined]


def _enum() -> ida_typeinf.tinfo_t | None:
    tif = types.get_named_tinfo(abi.IMM_ENUM_NAME)
    if tif is None or not tif.is_enum():
        if not OCamlImmEnum.plugin_initialize():
            return None
        tif = types.get_named_tinfo(abi.IMM_ENUM_NAME)
    return tif


# --- what a function returns (from its instructions) ---------------------------------------------------
def function_kind(ea: int) -> Kind | None:
    """Bool / unit result of the OCaml function at ``ea`` (None: not proven).

    Proven from the instructions (:mod:`src.core.retkind`) or, for a Stdlib function whose code is too loopy to
    prove (``List.mem``, ``String.equal``), declared by the Stdlib interface in the knowledge base (S1, only when
    the function's prototype has the table's arity). The knowledge-base answer is not cached: prototypes may come later."""
    kind = _proven_kind(ea)
    if kind is not None:
        return kind
    f = ida_funcs.get_func(ida_insn.resolve_thunk(ea))
    if f is None or not _in_ocaml_code(f.start_ea):
        return None
    try:
        return stdlib_names.result_kind(f.start_ea)
    except Exception as exc:  # noqa: BLE001 - never raise into Hex-Rays
        log.debug(f"values: stdlib kind of 0x{f.start_ea:X}: {type(exc).__name__}: {exc}")
        return None


def _proven_kind(ea: int) -> Kind | None:
    f = ida_funcs.get_func(ida_insn.resolve_thunk(ea))
    if f is None or not _in_ocaml_code(f.start_ea):
        return None
    start = f.start_ea
    if start in _kinds:
        return _kinds[start]
    if start in _busy or len(_busy) >= _MAX_CALL_DEPTH:
        return None  # a cycle / too deep: unproven, and not cached (the answer depends on the entry point)
    _busy.append(start)
    try:
        insns, names = ida_insn.decode_with_names(start)
        kind = retkind.classify(insns, names, lambda target, _name: function_kind(target)) if insns else None
    except Exception as exc:  # noqa: BLE001 - never raise into Hex-Rays
        log.debug(f"values: function 0x{start:X}: {type(exc).__name__}: {exc}")
        kind = None
    finally:
        _busy.pop()
    if not _busy:  # only results computed from scratch are kept: nested ones may carry a cut cycle
        _kinds[start] = kind
    return kind


# --- ctree ---------------------------------------------------------------------------------------------
def _strip(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    while e.op == ida_hexrays.cot_cast:
        e = e.x
    return e


def _num(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t | None:
    s = _strip(e)
    return s if s.op == ida_hexrays.cot_num else None


def _callee_ea(call: ida_hexrays.cexpr_t) -> tuple[str, int]:
    f = _strip(call.x)
    if f.op == ida_hexrays.cot_obj:
        return norm_name(ida_name.get_name(f.obj_ea) or ""), f.obj_ea
    return "", -1


def is_imm_num(num: ida_hexrays.cexpr_t) -> bool:
    return num.n.nf.type_name == abi.IMM_ENUM_NAME and num.type.is_enum()


def set_imm_enum(num: ida_hexrays.cexpr_t, name: str) -> bool:
    """Make ``num`` print as the ``ocaml_imm`` member ``name`` (False: left unchanged)."""
    tif = _enum()
    if tif is None or num.op != ida_hexrays.cot_num or is_imm_num(num):
        return False
    nf = num.n.nf
    nf.flags = ida_bytes.FF_0ENUM
    nf.opnum = chr(0)
    nf.type_name = abi.IMM_ENUM_NAME
    nf.serial = values.imm_serial(name)
    nf.props = chr(_NF_FIXED | _NF_VALID)
    num.type = tif
    return True


class _Collect(ida_hexrays.ctree_visitor_t):
    """Assignments to locals, locals modified otherwise, and how many numbers each address has."""

    _ASSIGN = frozenset(range(ida_hexrays.cot_asgbor, ida_hexrays.cot_asgumod + 1))
    _MUTATING = frozenset({ida_hexrays.cot_postinc, ida_hexrays.cot_postdec, ida_hexrays.cot_preinc,
                           ida_hexrays.cot_predec})  # fmt: skip

    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.defs: dict[int, list[ida_hexrays.cexpr_t]] = {}
        self.bad: set[int] = set()
        self.nums: dict[int, int] = {}

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        op = e.op
        if op == ida_hexrays.cot_num:
            self.nums[e.ea] = self.nums.get(e.ea, 0) + 1
        elif op == ida_hexrays.cot_asg:
            x = _strip(e.x)
            if x.op == ida_hexrays.cot_var:
                self.defs.setdefault(x.v.idx, []).append(e.y)
        elif op in self._ASSIGN or op in self._MUTATING or op == ida_hexrays.cot_ref:
            x = _strip(e.x)
            if x.op == ida_hexrays.cot_var:
                self.bad.add(x.v.idx)
        return 0


class _Naming(ida_hexrays.ctree_visitor_t):
    def __init__(self, cfunc: ida_hexrays.cfunc_t) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.cfunc = cfunc
        c = _Collect()
        c.apply_to(cfunc.body, None)
        self.defs, self.bad, self.nums = c.defs, c.bad, c.nums
        self.memo: dict[int, Kind | None] = {}
        self.fn_kind = function_kind(cfunc.entry_ea)
        self.named = 0

    # kinds of expressions -----------------------------------------------------------------------------
    def kind(self, e: ida_hexrays.cexpr_t) -> Kind | None:
        e = _strip(e)
        if e.op == ida_hexrays.cot_call:
            name, ea = _callee_ea(e)
            if not name:
                return None
            k = values.prim_kind(name)
            if k is None and ea != -1:
                k = function_kind(ea)
            return k
        if e.op == ida_hexrays.cot_var:
            return self.var_kind(e.v.idx)
        return None

    def is_compare_result(self, e: ida_hexrays.cexpr_t) -> bool:
        """A call to a three-way comparison primitive, or a local assigned only such results."""
        e = _strip(e)
        if e.op == ida_hexrays.cot_call:
            return _callee_ea(e)[0] in values.INT_COMPARE_PRIMS
        if e.op == ida_hexrays.cot_var:
            idx = e.v.idx
            lv = self.cfunc.get_lvars()[idx]
            defs = self.defs.get(idx)
            return bool(
                defs and not lv.is_arg_var and idx not in self.bad and all(self.is_compare_result(d) for d in defs)
            )
        return False

    def var_kind(self, idx: int) -> Kind | None:
        if idx in self.memo:
            return self.memo[idx]
        self.memo[idx] = None  # cycles: unproven
        lv = self.cfunc.get_lvars()[idx]
        res: Kind | None = None
        if not lv.is_arg_var and idx not in self.bad and self.defs.get(idx):
            ks: set[Kind] = set()
            ok = True
            for rhs in self.defs[idx]:
                n = _num(rhs)
                if n is not None:  # a constant is compatible with both kinds, it proves none
                    ok = ok and int(n.numval()) in (abi.VAL_FALSE, abi.VAL_TRUE)
                    continue
                k = self.kind(rhs)
                if k is None:
                    ok = False
                    break
                ks.add(k)
            if ok and len(ks) == 1:
                res = next(iter(ks))
        self.memo[idx] = res
        return res

    # naming -------------------------------------------------------------------------------------------
    def name(self, num: ida_hexrays.cexpr_t, kind: Kind | None) -> None:
        if kind is None or self.nums.get(num.ea, 0) != 1:
            return
        n = values.imm_name(kind, int(num.numval()))
        if n is not None and set_imm_enum(num, n):
            self.named += 1

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        try:
            op = e.op
            if op in (ida_hexrays.cot_eq, ida_hexrays.cot_ne):
                for val, const in ((e.x, e.y), (e.y, e.x)):
                    n = _num(const)
                    if n is not None:
                        k = self.kind(val)
                        if k is Kind.BOOL:  # a unit is never compared
                            self.name(n, k)
                        break
            elif op == ida_hexrays.cot_asg:
                x = _strip(e.x)
                n = _num(e.y)
                if x.op == ida_hexrays.cot_var and n is not None:
                    self.name(n, self.var_kind(x.v.idx))
            elif op == ida_hexrays.cot_call:
                name, _ = _callee_ea(e)
                for i in values.BOOL_PARAMS.get(name, ()):
                    if i < e.a.size() and (n := _num(e.a[i])) is not None:
                        self.name(n, Kind.BOOL)
        except Exception as exc:  # noqa: BLE001 - never raise into Hex-Rays
            log.error(f"values: {type(exc).__name__}: {exc} (expression left unchanged)")
        return 0

    def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
        try:
            if ins.op == ida_hexrays.cit_return and self.fn_kind is not None:
                n = _num(ins.creturn.expr)
                if n is not None:
                    self.name(n, self.fn_kind)
        except Exception as exc:  # noqa: BLE001
            log.error(f"values: {type(exc).__name__}: {exc} (statement left unchanged)")
        return 0


def name_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Name the bool / unit immediates of a finished function; returns how many were named."""
    if not enabled:
        return 0
    nm = _Naming(cfunc)
    nm.apply_to(cfunc.body, None)
    return nm.named


# --- Val_bool(cmp) and Val_not(x) (structural) ---------------------------------------------------------
_CMP_OPS = frozenset({
    ida_hexrays.cot_eq, ida_hexrays.cot_ne, ida_hexrays.cot_slt, ida_hexrays.cot_sle, ida_hexrays.cot_sgt,
    ida_hexrays.cot_sge, ida_hexrays.cot_ult, ida_hexrays.cot_ule, ida_hexrays.cot_ugt, ida_hexrays.cot_uge,
    ida_hexrays.cot_lnot, ida_hexrays.cot_land, ida_hexrays.cot_lor,
})  # fmt: skip
_REL_OPS = frozenset({
    ida_hexrays.cot_eq, ida_hexrays.cot_ne, ida_hexrays.cot_slt, ida_hexrays.cot_sle, ida_hexrays.cot_sgt,
    ida_hexrays.cot_sge, ida_hexrays.cot_ult, ida_hexrays.cot_ule, ida_hexrays.cot_ugt, ida_hexrays.cot_uge,
})  # fmt: skip
VAL_BOOL, VAL_NOT = "Val_bool", "Val_not"
_unsafe: set[int] = set()  # functions whose rewrite did not verify (kept plain for the session)


def _helper(e: ida_hexrays.cexpr_t) -> str:
    return e.x.helper if e.op == ida_hexrays.cot_call and e.x.op == ida_hexrays.cot_helper else ""


def _is_num(e: ida_hexrays.cexpr_t, v: int) -> bool:
    n = _num(e)
    return n is not None and int(n.numval()) == v


def _bool_of(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t | None:
    """``cmp`` of ``2 * cmp + 1`` / ``(cmp << 1) + 1`` / ``cmp * 2 + 1`` (a tagged C comparison), else None."""
    e = _strip(e)
    if e.op != ida_hexrays.cot_add:
        return None
    for a, b in ((e.x, e.y), (e.y, e.x)):
        if not _is_num(b, 1):
            continue
        a = _strip(a)
        if a.op == ida_hexrays.cot_mul:
            for c, k in ((a.x, a.y), (a.y, a.x)):
                if _is_num(k, 2) and _strip(c).op in _CMP_OPS:
                    return _strip(c)
        elif a.op == ida_hexrays.cot_shl and _is_num(a.y, 1) and _strip(a.x).op in _CMP_OPS:
            return _strip(a.x)
    return None


class _Find(ida_hexrays.ctree_visitor_t):
    def __init__(self, nm: _Naming) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.nm = nm
        self.bools: list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]] = []
        self.nots: list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]] = []
        self.longs: list[tuple[ida_hexrays.cexpr_t, int]] = []  # (number node, k): compare of a compare result

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op in _REL_OPS:
            for val, const in ((e.x, e.y), (e.y, e.x)):
                n = _num(const)
                if n is not None and self.nm.is_compare_result(val):
                    k = values.tagged_constant(int(n.numval()))
                    if k is not None and -1 <= k <= 1:
                        self.longs.append((n, k))
                    break
        cmp = _bool_of(e)
        if cmp is not None:
            self.bools.append((e, cmp))
            return 0
        # ml_add(ml_sub(Val_long(0), x), Val_long(1)) with x a proven bool: ``not x`` (4 - x)
        if _helper(e) == "ml_add" and e.a.size() == 2 and _helper(e.a[1]) == VAL_LONG:
            inner = e.a[0]
            if (
                _helper(inner) == "ml_sub" and inner.a.size() == 2 and _helper(inner.a[0]) == VAL_LONG
                and _is_num(inner.a[0].a[0], 0) and _is_num(e.a[1].a[0], 1)
                and self.nm.kind(inner.a[1]) is Kind.BOOL
            ):  # fmt: skip
                self.nots.append((e, inner.a[1]))
        return 0


VAL_LONG = "Val_long"


def _k_num(template: ida_hexrays.cexpr_t, k: int) -> ida_hexrays.cexpr_t:
    """The number ``k`` at the position of ``template`` (``-n`` is a ``cot_neg``: a 4-byte number would print as
    ``0xFFFFFFFE``). A number template is copied (``make_num`` objects misbehave inside hooks); for any other
    node the number is built by hand, like the field view does."""
    if template.op == ida_hexrays.cot_num:
        num = ida_hexrays.cexpr_t(template)
        num.n._value = abs(k)
    else:
        num = ida_hexrays.cexpr_t()
        num.op = ida_hexrays.cot_num
        c = ida_hexrays.cnumber_t(0)
        c._value = abs(k)
        num.n = c
        num.ea = template.ea
    num.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT)
    if k >= 0:
        return num
    neg = ida_hexrays.cexpr_t(ida_hexrays.cot_neg, num)
    neg.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT)
    neg.ea = template.ea
    return neg


def _call(template: ida_hexrays.cexpr_t, name: str, arg: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    cargs = ida_hexrays.carglist_t()
    carg = ida_hexrays.carg_t()
    carg.assign(arg)
    cargs.push_back(carg)
    call = ida_hexrays.call_helper(template.type, cargs, name)
    call.ea = template.ea
    return call


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """``2 * (a == b) + 1`` -> ``Val_bool(a == b)``; ``4 - x`` of a proven bool -> ``Val_not(x)``. Returns the count.

    Journaled and verified like the match view's ``Val_long`` rewrite: a function that would not verify keeps
    its plain ctree (remembered for the session)."""
    from src.ida import ctree

    ea = cfunc.entry_ea
    if not structural or ea in _unsafe:
        return 0
    journal: list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]] = []
    err = ""
    try:
        nm = _Naming(cfunc)
        f = _Find(nm)
        f.apply_to(cfunc.body, None)
        for num, k in f.longs:  # ``caml_compare(a, b) == 1`` -> ``== Val_long(0)``
            call = _call(num, VAL_LONG, _k_num(num, k))
            ctree.replace(num, call)
            journal.append((num, call))
        for node, inner in f.bools:
            call = _call(node, VAL_BOOL, inner)
            ctree.replace(node, call)
            journal.append((node, call))
        for node, inner in f.nots:
            call = _call(node, VAL_NOT, inner)
            ctree.replace(node, call)
            journal.append((node, call))
        if journal:
            try:
                cfunc.verify(ida_hexrays.ALLOW_UNUSED_LABELS, True)
            except Exception:  # noqa: BLE001  (RuntimeError = an INTERR)
                err = "the rewritten ctree failed verification"
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        log.error(f"values: {err} in function 0x{ea:X}")
    if err:
        while journal:
            dst, old = journal.pop()
            ctree.replace(dst, old)
        _unsafe.add(ea)
        log.debug(f"values: {err}; function 0x{ea:X} left without Val_bool")
        return 0
    return len(journal)
