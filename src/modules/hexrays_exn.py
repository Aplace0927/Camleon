"""OCaml exceptions as values in Hex-Rays pseudocode (Phase 2 / S2).

``hxe_maturity == CMAT_FINAL`` (*ctree*, displayed text only; its comments go through ``src.ida.hx_cmts``, N14):

* **raise sites** -- the allocation of an exception value followed by its stores is folded into
  the constructor call, and ``caml_raise_exn`` / ``caml_reraise_exn`` / ``CAML_RAISE_NOTRACE``
  become ``RAISE`` / ``RERAISE`` / ``RAISE_NOTRACE``::

      v1 = CAML_ALLOC(3LL, 0LL); *v1 = camlS03_exn.My_error; v1[1] = (value)OCamlString_too_big..;
      v1[2] = a0; caml_raise_exn((value)v1);                 ==>  RAISE(My_error("too big", a0));
      caml_raise_exn(camlS03_exn.Simple);                    ==>  RAISE(camlS03_exn.Simple);
      caml_raise_exn(camlStdlib[12]);                        ==>  RAISE((value)&caml_exn_Division_by_zero);

  The constructor is named from the address that holds the exception id: a module-block field
  (names recovered by ``src.core.modblock``: ``My_error`` of ``camlS03_exn``, the ``Not_found`` ...
  re-exports of ``camlStdlib``, computed on demand when Stdlib was not identified), a static block
  (flambda, ``caml_exn_<Name>`` of the predefined exceptions: the Stdlib re-export fields are
  shown as that symbol). A value that is built but not raised (``Wrapped (Failure "x")``) is
  folded the same way. ``Match_failure`` / ``Assert_failure`` show their location triple.
* **handlers** -- the variable that receives ``CAML_TRY_BEGIN()`` (and every variable compared
  with an exception constructor) is an exception value: it is named ``exn`` / ``exn_1`` ... and
  typed ``value``; ``*exn`` becomes ``Exn_id(exn)`` and ``exn[k]`` becomes ``Exn_arg(exn, k - 1)``
  (arguments count from 0); constructors that appear in comparisons are normalised the same way
  as at raise sites (``exn != (value)&caml_exn_Not_found``).
* **coverage** -- Hex-Rays shows the handler of a ``try`` once, under ``if (exn)`` right after
  ``exn = CAML_TRY_BEGIN()`` (the edge from every call in the body is implicit: it is the
  ``r14->exn_handler`` chain). A CFG walk over the instructions (``core.exceptions.try_coverage``)
  tells which calls are inside which ``try``; the pass marks them with comments (``// in try 1``)
  and lists them at the ``CAML_TRY_BEGIN`` statement. The comments are set on the decompiled
  function only (they would be stored only if the user saves comments in that function).

* **noreturn repair** -- ``install()`` clears the false ``FUNC_NORET`` of functions that return only
  through a handler (:func:`repair_noreturn`), so Hex-Rays keeps the code after calls to them and
  shows the handlers behind them. It is a repair of the database and stays when the view is off.

Anything that does not match is left unchanged, and every exception is logged and swallowed:
decompilation must never fail because of this pass. Toggle ``Edit/Camleon/Toggle exception
view`` (persisted under ``"exn_view"``, default ON through Identify All Units); API ``install() /
uninstall() / is_installed() / toggle() / restore() / enable()``. The result is pseudocode, not
compilable C.
"""

from __future__ import annotations

from dataclasses import dataclass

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
from src.core.exceptions import (
    LOCATION_EXCEPTIONS,
    ExnRef,
    arg_index,
    decode_location,
    decode_static_value,
    resolve_block,
    resolve_slot,
    returns_via_handler,
    split_exception_string,
    try_coverage,
)
from src.core.init_view import binding_of, pretty_symbol
from src.core.modblock import ModuleField, read_ocaml_string
from src.ida import hxorder
from src.ida import ctree, hx_cmts
from src.ida import insn as ida_insn
from src.ida import log
from src.ida.reader import IdaReader
from src.modules import program

STORE_KEY = "exn_view"
H_TRY_BEGIN = "CAML_TRY_BEGIN"
H_ALLOC = "CAML_ALLOC"
RAISERS = {  # callee name -> name shown
    "caml_raise_exn": "RAISE",
    "caml_reraise_exn": "RERAISE",
    "CAML_RAISE_NOTRACE": "RAISE_NOTRACE",
}
EXN_ID, EXN_ARG = "Exn_id", "Exn_arg"  # how a read of an exception value is spelled
CMT_PREFIX = "try "  # every comment this pass writes starts with it
MAX_STR = 60  # longest string shown as a literal argument
# calls that are not a way out of a try body (they never raise an OCaml exception)
_NO_RAISE = ("caml_call_gc", "caml_alloc", "caml_call_realloc_stack", "caml_modify",
             "caml_initialize", "caml_raise_exn", "caml_reraise_exn", "caml_ml_array_bound_error")  # fmt: skip

_hooks: _ExnHooks | None = None
_reader: IdaReader | None = None
_fields: dict[str, tuple[int, list[ModuleField]] | None] = {}  # unit -> (block ea, fields)
_resolved: dict[tuple[str, int], ExnRef | None] = {}  # (kind, ea) -> constructor
_locals: dict[int, ExnRef] = {}  # lvar -> constructor of a local exception (``let exception E``)
_model: list = []  # [ProgramModel | None] (cached per install)
_profile: list = []  # [(db key, Profile)]


# --- environment ------------------------------------------------------------------------------------
def _rd() -> IdaReader:
    global _reader
    if _reader is None:
        _reader = IdaReader()
    return _reader


def _db_key() -> tuple[str, str]:
    return (ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "", ida_nalt.retrieve_input_file_md5().hex())


def _get_profile() -> abi.Profile:
    key = _db_key()
    if not _profile or _profile[0][0] != key:
        from src.modules import symbol  # local: keeps the module importable without symbol

        _profile[:] = [(key, symbol.detect_idb_profile())]
    return _profile[0][1]


def _get_model():  # noqa: ANN202 - ProgramModel | None
    if not _model:
        _model.append(program.load_model())
    return _model[0]


def _unit_fields(unit) -> tuple[int, list[ModuleField]] | None:  # noqa: ANN001
    """``(module block ea, fields)`` of a unit: the stored analysis, else computed (not stored)."""
    if unit.name in _fields:
        return _fields[unit.name]
    from src.modules import modblock

    res: tuple[int, list[ModuleField]] | None = None
    try:
        stored = modblock.module_fields(unit.name)
        block = modblock.module_block_ea(unit.name)
        if stored and block is not None:
            res = (block, stored)
        else:
            got = modblock.analyze_unit(unit, _get_profile())
            if got is not None:
                res = (got[0], got[1])
    except Exception as exc:  # noqa: BLE001 - unit without a usable module block
        log.debug(f"exception view: module fields of {unit.name}: {type(exc).__name__}: {exc}")
    _fields[unit.name] = res
    return res


def _fields_of(ea: int):  # noqa: ANN202 - FieldLookup
    model = _get_model()
    if model is None:
        return None
    unit = model.unit_of(ea)
    if unit is None:
        return None
    got = _unit_fields(unit)
    if got is None:
        return None
    block, fields = got
    if not block <= ea < block + abi.WORD_SIZE * len(fields):
        return None
    return unit.name, block, fields


def _own_unit(entry_ea: int) -> str:
    model = _get_model()
    unit = model.code_unit_of(entry_ea) if model is not None else None
    return unit.name if unit is not None else ""


# --- ctree helpers ----------------------------------------------------------------------------------
def _strip(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    while e.op == ida_hexrays.cot_cast:
        e = e.x
    return e


def _copy(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    return ida_hexrays.cexpr_t(e)


def _tinfo(decl: str, fallback: int = ida_typeinf.BT_INT64) -> ida_typeinf.tinfo_t:
    tif = ida_typeinf.tinfo_t()
    if ida_typeinf.parse_decl(tif, None, decl, ida_typeinf.PT_SIL) is None:
        tif = ida_typeinf.tinfo_t(fallback)
    return tif


def _callee_name(e: ida_hexrays.cexpr_t) -> str:
    """Name of a call's callee: the symbol, or the helper name (``CAML_ALLOC``)."""
    f = _strip(e.x)
    if f.op == ida_hexrays.cot_helper:
        return f.helper
    if f.op == ida_hexrays.cot_obj:
        return pat.norm_name(ida_name.get_name(f.obj_ea) or "")
    return ""


def _make_call(ret: ida_typeinf.tinfo_t, name: str, args: list[ida_hexrays.cexpr_t], ea: int) -> ida_hexrays.cexpr_t:
    cargs = ida_hexrays.carglist_t()
    for a in args:
        carg = ida_hexrays.carg_t()
        carg.assign(a)
        cargs.push_back(carg)
    call = ida_hexrays.call_helper(ret, cargs, name)
    call.ea = ea
    return call


def _var_idx(e: ida_hexrays.cexpr_t) -> int | None:
    s = _strip(e)
    return s.v.idx if s.op == ida_hexrays.cot_var else None


class _Counter(ida_hexrays.ctree_visitor_t):
    """Occurrences of every local."""

    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.n: dict[int, int] = {}

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op == ida_hexrays.cot_var:
            self.n[e.v.idx] = self.n.get(e.v.idx, 0) + 1
        return 0


# --- recognising constructors -----------------------------------------------------------------------
def _slot_ea(s: ida_hexrays.cexpr_t) -> int | None:
    """Address of the module-block word an (already stripped) expression reads."""
    if s.op == ida_hexrays.cot_obj:
        return s.obj_ea
    if s.op == ida_hexrays.cot_memref and _strip(s.x).op == ida_hexrays.cot_obj:
        return _strip(s.x).obj_ea + s.m
    if s.op == ida_hexrays.cot_idx:
        base, k = _strip(s.x), _strip(s.y)
        if base.op == ida_hexrays.cot_obj and k.op == ida_hexrays.cot_num:
            return base.obj_ea + abi.WORD_SIZE * int(k.numval())
    if s.op == ida_hexrays.cot_ptr:  # ``*((_QWORD **)&camlStdlib + 7)`` (Hex-Rays scales by the pointee)
        a = _strip(s.x)
        if a.op == ida_hexrays.cot_add:
            base, k = _strip(a.x), _strip(a.y)
            if base.op == ida_hexrays.cot_ref and _strip(base.x).op == ida_hexrays.cot_obj \
                    and k.op == ida_hexrays.cot_num:  # fmt: skip
                return _strip(base.x).obj_ea + abi.WORD_SIZE * int(k.numval())
    return None


def exn_of(e: ida_hexrays.cexpr_t) -> ExnRef | None:
    """The exception constructor an expression evaluates to (``None`` if it is not one)."""
    s = _strip(e)
    if s.op == ida_hexrays.cot_var:
        return _locals.get(s.v.idx)
    if s.op == ida_hexrays.cot_ref:
        inner = _strip(s.x)
        if inner.op != ida_hexrays.cot_obj:
            return None
        key = ("block", inner.obj_ea)
        if key not in _resolved:
            _resolved[key] = resolve_block(_rd(), inner.obj_ea)
        return _resolved[key]
    ea = _slot_ea(s)
    if ea is None:
        return None
    key = ("slot", ea)
    if key not in _resolved:
        _resolved[key] = resolve_slot(_rd(), ea, _fields_of)
    return _resolved[key]


def _predef_block(name: str) -> int | None:
    ea = ida_name.get_name_ea(ida_idaapi.BADADDR, abi.PREDEF_EXN_SYMBOL_PREFIX + name)
    return None if ea == ida_idaapi.BADADDR else ea


def _readable(e: ida_hexrays.cexpr_t, ref: ExnRef) -> bool:
    """Does the expression already show the constructor's name (module member, ``caml_exn_X``)?"""
    s = _strip(e)
    if s.op == ida_hexrays.cot_var:
        return True  # a local exception (named at its allocation) or an exception variable
    if s.op == ida_hexrays.cot_memref:
        return True  # ``camlUnit.My_error``: the member of the module block struct
    if s.op == ida_hexrays.cot_ref and _strip(s.x).op == ida_hexrays.cot_obj:
        name = pat.norm_name(ida_name.get_name(_strip(s.x).obj_ea) or "")
        return name == abi.PREDEF_EXN_SYMBOL_PREFIX + ref.name
    return False  # ``camlStdlib[7]``, ``&camlUnit__Pmakeblock_644`` (flambda): no name in sight


def _norm_id(e: ida_hexrays.cexpr_t, own: str) -> ida_hexrays.cexpr_t | None:
    """A readable replacement for a constructor expression, ``None`` if it is readable already.

    Predefined exceptions become the runtime symbol ``(value)&caml_exn_<Name>`` (the Stdlib
    re-export fields hold exactly that address); the others, which only have an anonymous slot or
    static block, become ``EXN("Name")``.
    """
    ref = exn_of(e)
    if ref is None or _readable(e, ref):
        return None
    ea = _predef_block(ref.name) if ref.predefined else None
    if ea is not None:
        obj = ida_hexrays.cexpr_t()
        obj.op = ida_hexrays.cot_obj
        obj.obj_ea = ea
        obj.type = _tinfo("char *;")
        cast = ida_hexrays.cexpr_t(ida_hexrays.cot_cast, ida_hexrays.make_ref(obj))
        cast.type = e.type  # the operand it replaces: the surrounding comparison must still typecheck
        return cast
    lit = ida_hexrays.cexpr_t()
    lit.op = ida_hexrays.cot_str
    lit.string = ref.display(own)
    lit.type = _tinfo("char *;")
    return _make_call(e.type, "EXN", [lit], e.ea)


def _elem_size(v: ida_hexrays.cexpr_t) -> int:
    """Byte size of what the pointer variable points to (a word when unknown)."""
    if v.type.is_ptr():
        n = v.type.get_pointed_object().get_size()
        if 0 < n < (1 << 20):
            return n
    return abi.WORD_SIZE


def exn_field(e: ida_hexrays.cexpr_t) -> tuple[ida_hexrays.cexpr_t, int] | None:
    """``(variable, field)`` when ``e`` loads word ``field`` of the block a local points to.

    Shapes (Hex-Rays prints the same load differently depending on the variable's type):
    ``*v``, ``v[k]``, ``*(T *)(v + bytes)`` (``v`` an integer), ``*(v + k)`` (``v`` a pointer),
    ``v->fK`` (a block struct from the type propagation) and the int view's ``Field(v, k)``.
    """
    op = e.op
    if op == ida_hexrays.cot_ptr:
        x = _strip(e.x)
        if x.op == ida_hexrays.cot_var:
            return x, 0
        if x.op == ida_hexrays.cot_add:
            v, k = _strip(x.x), _strip(x.y)
            if v.op == ida_hexrays.cot_var and k.op == ida_hexrays.cot_num:
                n = int(k.numval())
                if v.type.is_ptr():
                    return v, n
                if n % abi.WORD_SIZE == 0:
                    return v, n // abi.WORD_SIZE
    elif op == ida_hexrays.cot_idx:
        v, k = _strip(e.x), _strip(e.y)
        if v.op == ida_hexrays.cot_var and k.op == ida_hexrays.cot_num:
            off = int(k.numval()) * _elem_size(v)
            if off % abi.WORD_SIZE == 0 and e.type.get_size() == abi.WORD_SIZE:
                return v, off // abi.WORD_SIZE
    elif op == ida_hexrays.cot_memref and _strip(e.x).op == ida_hexrays.cot_idx:
        # ``v[k].f0`` with ``v`` a block struct pointer: element ``k`` is ``sizeof`` bytes wide
        idx = _strip(e.x)
        v, k = _strip(idx.x), _strip(idx.y)
        if v.op == ida_hexrays.cot_var and k.op == ida_hexrays.cot_num:
            off = int(k.numval()) * _elem_size(v) + e.m
            if off % abi.WORD_SIZE == 0:
                return v, off // abi.WORD_SIZE
    elif op == ida_hexrays.cot_memptr:
        v = _strip(e.x)
        if v.op == ida_hexrays.cot_var and e.m % abi.WORD_SIZE == 0:
            return v, e.m // abi.WORD_SIZE
    elif op == ida_hexrays.cot_call and _callee_name(e) == "Field" and e.a.size() == 2:
        v, k = _strip(e.a[0]), _strip(e.a[1])
        if v.op == ida_hexrays.cot_var and k.op == ida_hexrays.cot_num:
            return v, int(k.numval())
    return None


# --- arguments --------------------------------------------------------------------------------------
def _string_literal(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t | None:
    """``(value)OCamlString_x`` -> ``"x"`` when the address holds a short printable string."""
    s = _strip(e)
    if s.op == ida_hexrays.cot_ref:
        s = _strip(s.x)
    if s.op != ida_hexrays.cot_obj:
        return None
    text = read_ocaml_string(_rd(), s.obj_ea, MAX_STR)
    if not text or not text.isprintable() or "\\" in text or '"' in text:
        return None
    lit = ida_hexrays.cexpr_t()
    lit.op = ida_hexrays.cot_str
    lit.string = text
    lit.type = _tinfo("char *;")
    lit.ea = e.ea
    return lit


def _num(v: int, ea: int = 0) -> ida_hexrays.cexpr_t:
    n = ida_hexrays.make_num(v)
    n.ea = ea
    return n


def _location_arg(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t | None:
    """The static ``(file, line, col)`` of Match/Assert_failure as ``LOC("f.ml", l, c)``."""
    s = _strip(e)
    if s.op == ida_hexrays.cot_ref:
        s = _strip(s.x)
    if s.op != ida_hexrays.cot_obj:
        return None
    loc = decode_location(_rd(), s.obj_ea)
    if loc is None:
        return None
    file, line, col = loc
    args = [_num(line), _num(col)]
    lit = ida_hexrays.cexpr_t()
    lit.op = ida_hexrays.cot_str
    lit.string = file
    lit.type = _tinfo("char *;")
    return _make_call(_tinfo("value;"), "LOC", [lit, *args], e.ea)


def _static_arg(a, ea: int, own: str) -> ida_hexrays.cexpr_t:  # noqa: ANN001 - StaticArg
    if a.kind == "int":
        return _num(int(a.value))
    if a.kind == "exn":
        ref, args = a.value
        return _make_call(_tinfo("value;"), ref.display(own), [_static_arg(x, ea, own) for x in args], ea)
    lit = ida_hexrays.cexpr_t()
    lit.op = ida_hexrays.cot_str
    lit.type = _tinfo("char *;")
    if a.kind == "str":
        lit.string = str(a.value)
        return lit
    file, line, col = a.value
    lit.string = file
    return _make_call(_tinfo("value;"), "LOC", [lit, _num(line), _num(col)], ea)


def _static_value(e: ida_hexrays.cexpr_t, own: str) -> ida_hexrays.cexpr_t | None:
    """``&camlUnit__Pmakeblock_N`` holding a constant exception value -> ``Name("arg", 7)``."""
    s = _strip(e)
    if s.op != ida_hexrays.cot_ref or _strip(s.x).op != ida_hexrays.cot_obj:
        return None
    ea = _strip(s.x).obj_ea
    key = ("value", ea)
    if key not in _resolved:
        _resolved[key] = decode_static_value(_rd(), ea)
    got = _resolved[key]
    if got is None:
        return None
    ref, args = got
    return _make_call(e.type, ref.display(own), [_static_arg(a, e.ea, own) for a in args], e.ea)


def _ctor_arg(ref: ExnRef, e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    if ref.name in LOCATION_EXCEPTIONS:
        loc = _location_arg(e)
        if loc is not None:
            return loc
    lit = _string_literal(e)
    return lit if lit is not None else _copy(e)


# --- the rewriting ----------------------------------------------------------------------------------
@dataclass(slots=True)
class _Stats:
    ctors: int = 0
    raises: int = 0
    derefs: int = 0
    vars: int = 0
    comments: int = 0

    @property
    def total(self) -> int:
        return self.ctors + self.raises + self.derefs + self.vars + self.comments


class _Pass:
    """One decompiled function."""

    def __init__(self, cfunc: ida_hexrays.cfunc_t) -> None:
        self.cfunc = cfunc
        self.own = _own_unit(cfunc.entry_ea)
        _locals.clear()
        self.stats = _Stats()
        self.blocks: list[ida_hexrays.cblock_t] = []
        self.try_vars: list[int] = []  # lvars assigned from CAML_TRY_BEGIN, in order
        self.exn_vars: dict[int, None] = {}  # every exception-valued lvar (ordered set)
        self.begins: list[ida_hexrays.cexpr_t] = []  # the CAML_TRY_BEGIN assignments

    # -- discovery ---------------------------------------------------------------------------------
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
                if e.op == ida_hexrays.cot_asg:
                    rhs = _strip(e.y)
                    v = _var_idx(e.x)
                    if v is not None and rhs.op == ida_hexrays.cot_call and _callee_name(rhs) == H_TRY_BEGIN:
                        if v not in me.try_vars:
                            me.try_vars.append(v)
                        me.exn_vars.setdefault(v)
                        me.begins.append(e)
                elif e.op in (ida_hexrays.cot_eq, ida_hexrays.cot_ne):
                    for a, b in ((e.x, e.y), (e.y, e.x)):
                        s = _strip(a)
                        fld = exn_field(s)
                        v = _var_idx(fld[0]) if fld is not None and fld[1] == 0 else _var_idx(s)
                        if v is not None and exn_of(b) is not None:
                            me.exn_vars.setdefault(v)
                return 0

        _Find().apply_to(self.cfunc.body, None)
        return bool(self.exn_vars) or self._has_raise()

    def _has_raise(self) -> bool:
        found = []

        class _V(ida_hexrays.ctree_visitor_t):
            def __init__(self) -> None:
                super().__init__(ida_hexrays.CV_FAST)

            def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
                if e.op == ida_hexrays.cot_call and _callee_name(e) in RAISERS:
                    found.append(1)
                return 0

        _V().apply_to(self.cfunc.body, None)
        return bool(found)

    # -- constructor folding (statements) -----------------------------------------------------------
    def find_local_ctors(self) -> None:
        """``v = CAML_ALLOC(2, 248); *v = "E"; v[1] = id`` is the constructor of a local exception."""
        for blk in self.blocks:
            items = list(blk)
            for i, st in enumerate(items[:-1]):
                alloc = self._alloc_of(st, 248)
                if alloc is None or alloc[1] != 2:
                    continue
                store = self._store_of(items[i + 1], alloc[0])
                lit = _string_literal(store[1]) if store is not None and store[0] == 0 else None
                parts = split_exception_string(lit.string) if lit is not None else None
                if parts is not None:
                    _locals[alloc[0]] = ExnRef(parts[1], parts[0])

    def fold_constructors(self) -> None:
        counts = _Counter()
        counts.apply_to(self.cfunc.body, None)
        for blk in self.blocks:
            try:
                self._fold_block(blk, counts.n)
            except Exception as exc:  # never raise into Hex-Rays
                log.error(f"exception view: {type(exc).__name__}: {exc} (block left unchanged)")

    def _alloc_of(self, st: ida_hexrays.cinsn_t, want_tag: int = 0) -> tuple[int, int] | None:
        """``(var, wosize)`` of ``v = CAML_ALLOC(n, want_tag)``."""
        if st.op != ida_hexrays.cit_expr or st.cexpr.op != ida_hexrays.cot_asg:
            return None
        v = _var_idx(st.cexpr.x)
        rhs = _strip(st.cexpr.y)
        if v is None or rhs.op != ida_hexrays.cot_call or _callee_name(rhs) != H_ALLOC or rhs.a.size() != 2:
            return None
        n, tag = _strip(rhs.a[0]), _strip(rhs.a[1])
        if n.op != ida_hexrays.cot_num or tag.op != ida_hexrays.cot_num or int(tag.numval()) != want_tag:
            return None
        return v, int(n.numval())

    @staticmethod
    def _store_of(st: ida_hexrays.cinsn_t, var: int) -> tuple[int, ida_hexrays.cexpr_t] | None:
        """``(field, value)`` of ``*v = x`` / ``v[k] = x``."""
        if st.op != ida_hexrays.cit_expr or st.cexpr.op != ida_hexrays.cot_asg:
            return None
        lhs = st.cexpr.x
        if lhs.op == ida_hexrays.cot_ptr and _var_idx(lhs.x) == var:
            return 0, st.cexpr.y
        if lhs.op == ida_hexrays.cot_idx and _var_idx(lhs.x) == var:
            k = _strip(lhs.y)
            if k.op == ida_hexrays.cot_num:
                return int(k.numval()), st.cexpr.y
        return None

    def _fold_block(self, blk: ida_hexrays.cblock_t, counts: dict[int, int]) -> None:
        items = list(blk)
        dead: list[ida_hexrays.cinsn_t] = []
        for i, st in enumerate(items):
            alloc = self._alloc_of(st)
            if alloc is None:
                continue
            var, n = alloc
            stores: dict[int, ida_hexrays.cexpr_t] = {}
            j = i + 1
            while j < len(items) and len(stores) < n:
                s = self._store_of(items[j], var)
                if s is None or s[0] in stores or not 0 <= s[0] < n:
                    break
                stores[s[0]] = s[1]
                j += 1
            if len(stores) != n or n < 1 or j >= len(items):
                continue
            if any(it.label_num >= 0 for it in items[i + 1 : j]):
                continue  # a goto target in the middle: the block cannot be folded
            ref = exn_of(stores[0])
            if ref is None or counts.get(var, 0) != n + 2:  # alloc + n stores + the single use
                continue
            if st.label_num >= 0 and items[j].label_num >= 0:
                continue
            lbl = st.label_num
            if self._inline(items[j], var, ref, [stores[k] for k in range(1, n)], st.cexpr.y.ea):
                if lbl >= 0:
                    items[j].label_num = lbl  # the goto target is now the statement that raises
                dead.extend(items[i : j])
                self.stats.ctors += 1
                self.cfunc.get_lvars()[var].clear_used()  # no longer mentioned: hide its declaration
        for d in dead:
            if not blk.remove(d):
                log.debug("exception view: could not drop a statement")

    def _inline(self, use: ida_hexrays.cinsn_t, var: int, ref: ExnRef, args: list, ea: int) -> bool:
        if use.op == ida_hexrays.cit_expr:
            root = use.cexpr
        elif use.op == ida_hexrays.cit_return:
            root = use.creturn.expr
        else:
            return False
        hit: list[ida_hexrays.cexpr_t] = []

        class _Find(ida_hexrays.ctree_visitor_t):
            def __init__(self) -> None:
                super().__init__(ida_hexrays.CV_FAST)

            def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
                if e.op == ida_hexrays.cot_var and e.v.idx == var:
                    hit.append(e)
                return 0

        _Find().apply_to_exprs(root, None)
        if len(hit) != 1:
            return False
        target = hit[0]
        cargs = [_ctor_arg(ref, a) for a in args]
        new = _make_call(target.type, ref.display(self.own), cargs, target.ea)
        ctree.replace(target, new)
        return True

    # -- expressions -----------------------------------------------------------------------------------
    def rewrite_exprs(self) -> None:
        me = self

        class _Rw(ida_hexrays.ctree_visitor_t):
            def __init__(self) -> None:
                super().__init__(ida_hexrays.CV_FAST)

            def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
                try:
                    me._expr(e)
                except Exception as exc:  # never raise into Hex-Rays
                    log.error(f"exception view: {type(exc).__name__}: {exc} (expression left unchanged)")
                return 0

        _Rw().apply_to(self.cfunc.body, None)

    def _expr(self, e: ida_hexrays.cexpr_t) -> None:
        op = e.op
        if op == ida_hexrays.cot_call and _callee_name(e) in RAISERS:
            if e.a.size() == 1:
                new = _make_call(e.type, RAISERS[_callee_name(e)], [self._raised(e.a[0])], e.ea)
                ctree.replace(e, new)
                self.stats.raises += 1
            return
        if op in (ida_hexrays.cot_eq, ida_hexrays.cot_ne):
            for side in (e.x, e.y):
                new = _norm_id(side, self.own)
                if new is not None:
                    ctree.replace(side, new)
                    self.stats.derefs += 1
            return
        fld = exn_field(e)
        if fld is not None and _var_idx(fld[0]) in self.exn_vars:
            self._field(e, fld[0], fld[1])

    def _field(self, e: ida_hexrays.cexpr_t, var: ida_hexrays.cexpr_t, field: int) -> None:
        v = _copy(_strip(var))
        if field == 0:
            new = _make_call(e.type, EXN_ID, [v], e.ea)
        else:
            new = _make_call(e.type, EXN_ARG, [v, _num(arg_index(field) or 0)], e.ea)
        ctree.replace(e, new)
        self.stats.derefs += 1

    def _raised(self, arg: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
        """The argument of a raise: folded value, exception variable, or constructor (named)."""
        s = _strip(arg)
        if s.op in (ida_hexrays.cot_call, ida_hexrays.cot_var):
            return _copy(s)
        folded = _static_value(arg, self.own)
        if folded is not None:
            self.stats.ctors += 1
            return folded
        new = _norm_id(arg, self.own)
        return new if new is not None else _copy(arg)

    # -- variables -------------------------------------------------------------------------------------
    def name_vars(self) -> None:
        lvars = self.cfunc.get_lvars()
        taken = {lv.name for lv in lvars}
        n = 0
        for idx in self.exn_vars:
            if idx >= len(lvars):
                continue
            lv = lvars[idx]
            if lv.is_arg_var:
                continue
            if not lv.has_user_name:
                while True:
                    name = "exn" if n == 0 else f"exn_{n}"
                    n += 1
                    if name not in taken or name == lv.name:
                        break
                taken.add(name)
                lv.name = name
            self.stats.vars += 1

    # -- coverage comments --------------------------------------------------------------------------------
    def comment_coverage(self) -> None:
        if not self.try_vars:
            return
        entry = self.cfunc.entry_ea
        insns, names = ida_insn.decode_with_names(entry)
        matches = pat.find_all(insns, _get_profile(), names)

        def ignore(i) -> bool:  # noqa: ANN001
            t = i.branch_target
            n = pat.norm_name(names.get(t, "")) if t is not None else ""
            return n.startswith(_NO_RAISE)

        cov = try_coverage(insns, matches, ignore_call=ignore)
        if not cov.handlers:
            return
        number = {p: k + 1 for k, p in enumerate(sorted(cov.handlers))}
        ranges = {m.start_ea: m.end_ea for m in matches if m.kind is pat.Kind.TRY_PUSH}
        callee: dict[int, str] = {}  # call ea -> printable callee name
        stmts: dict[int, dict[int, None]] = {}  # push ea -> eas of the statements calling inside
        me = self

        class _Calls(ida_hexrays.ctree_visitor_t):
            def __init__(self) -> None:
                super().__init__(ida_hexrays.CV_FAST)

            def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
                root = (
                    ins.cexpr if ins.op == ida_hexrays.cit_expr
                    else ins.creturn.expr if ins.op == ida_hexrays.cit_return else None
                )  # fmt: skip
                if root is not None:
                    me._statement_calls(ins, root, cov, callee, stmts)
                return 0

        _Calls().apply_to(self.cfunc.body, None)
        # one comment per statement, at the CAML_TRY_BEGIN statement the whole list
        for push, sts in stmts.items():
            for st_ea in sts:
                self._comment(st_ea, f"{CMT_PREFIX}{number[push]}")
        lvars = self.cfunc.get_lvars()
        for beg in self.begins:
            push = next((p for p, end in ranges.items() if p <= beg.ea < end), None)
            if push is None:
                continue
            names_in = sorted({callee[c] for c in cov.calls_under(push) if c in callee})
            tail = f"; protects: {', '.join(names_in)}" if names_in else ""
            outer = cov.enclosing(push)
            where = f" (inside try {number[outer[0]]})" if outer else ""
            var = lvars[_var_idx(beg.x)].name if _var_idx(beg.x) is not None else "exn"
            self._comment(
                beg.ea, f"{CMT_PREFIX}{number[push]}{where}: handler runs when {var} != 0{tail}"
            )

    @staticmethod
    def _statement_calls(ins, root, cov, callee, stmts) -> None:  # noqa: ANN001
        class _V(ida_hexrays.ctree_visitor_t):
            def __init__(self) -> None:
                super().__init__(ida_hexrays.CV_FAST)

            def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
                if e.op == ida_hexrays.cot_call and e.ea in cov.innermost:
                    push = cov.innermost[e.ea]
                    name = _callee_name(e)
                    callee[e.ea] = (_effect_name(name) or pretty_symbol(name, _get_profile().symbol_sep)
                                    if name else "indirect call")
                    stmts.setdefault(push, {})[ins.ea] = None
                return 0

        _V().apply_to_exprs(root, None)

    def _comment(self, ea: int, text: str) -> None:
        if hx_cmts.put(self.cfunc, ea, ida_hexrays.ITP_SEMI, text, "exn"):
            self.stats.comments += 1


def _effect_name(name: str) -> str | None:
    """The S5 spelling the effects view will give a call (``caml_perform`` -> ``PERFORM``,
    ``camlStdlib__Effect_continue_447`` -> ``CONTINUE``): the coverage list is written before that pass runs."""
    if name in eff.RUNTIME_DISPLAY:
        return eff.RUNTIME_DISPLAY[name]
    if name.startswith("camlStdlib__Effect"):
        unit, binding = binding_of(name, _get_profile().symbol_sep)
        return eff.wrapper_helper(unit, binding)
    return None


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Rewrite one decompiled function in place; returns the number of changes made."""
    p = _Pass(cfunc)
    if not p.discover():
        return 0
    p.find_local_ctors()
    p.fold_constructors()
    p.rewrite_exprs()
    p.name_vars()
    try:
        p.comment_coverage()
    except Exception as exc:  # never raise into Hex-Rays
        log.error(f"exception view: {type(exc).__name__}: {exc} (coverage comments skipped)")
    return p.stats.total


# --- false FUNC_NORET on functions that return through a handler -----------------------------------------
def _is_noret(ea: int) -> bool:
    f = ida_funcs.get_func(ea)
    if f is None:
        return False
    if f.flags & ida_funcs.FUNC_THUNK:  # ``call f@PLT``: the stub inherits the flag, but follow it anyway
        tgt = ida_funcs.calc_thunk_func_target(f)
        if tgt and tgt[0] not in (ida_idaapi.BADADDR, ea):
            return _is_noret(tgt[0])
    return bool(f.flags & ida_funcs.FUNC_NORET)


def _mark_callers_dirty(ea: int) -> None:
    for ref in idautils.CodeRefsTo(ea, False):
        f = ida_funcs.get_func(ref)
        if f is not None:
            ida_hexrays.mark_cfunc_dirty(f.start_ea, False)


def repair_noreturn() -> int:
    """Clear ``FUNC_NORET`` on OCaml functions that return, but only through a ``try`` handler.

    A body that always raises (``try failwith "x" with Failure s -> ...``) ends in a call IDA knows
    is noreturn; the handler that holds the function's ``ret`` is reached only through ``lea r11,
    handler``, so IDA flags the function noreturn, and so, one after the other, the functions that
    call it. Hex-Rays then drops everything after each such call: the rest of the caller and the
    handlers of its later ``try`` blocks (S2 handler edge). Runs to a fixed point (clearing one flag
    can reveal the next). A repair of the database like N12's: it stays when the view is switched
    off (setting the flag again makes IDA trim the function at the call). Returns the number of
    flags cleared.
    """
    model = _get_model()
    if model is None or not ida_hexrays.init_hexrays_plugin():
        return 0
    cands = [
        ea
        for u in model.units
        for ea in idautils.Functions(u.code[0], u.code[1])
        if (f := ida_funcs.get_func(ea)) is not None and f.start_ea == ea and f.flags & ida_funcs.FUNC_NORET
    ]
    decoded: dict[int, tuple] = {}
    for ea in cands:
        insns, names = ida_insn.decode_with_names(ea)
        pushes = pat.find_try_push(insns, _get_profile(), names)
        if pushes:
            decoded[ea] = (insns, pushes)
    done = 0
    changed = True
    while changed and decoded:
        changed = False
        for ea in list(decoded):
            insns, pushes = decoded[ea]

            def noret_call(i) -> bool:  # noqa: ANN001
                t = i.branch_target
                return t is not None and _is_noret(t)

            if not returns_via_handler(insns, pushes, noret_call):
                continue
            f = ida_funcs.get_func(ea)
            f.flags &= ~ida_funcs.FUNC_NORET
            if ida_funcs.update_func(f):
                _mark_callers_dirty(ea)
                done += 1
            del decoded[ea]
            changed = True
    if done:
        log.info(f"exception view: noreturn flag cleared on {done} function(s) that return only through a try handler")
    return done


class _ExnHooks(ida_hexrays.Hexrays_Hooks):
    def maturity(self, cfunc: ida_hexrays.cfunc_t, new_maturity: int) -> int:
        if new_maturity != ida_hexrays.CMAT_FINAL:
            return 0
        try:
            rewrite_cfunc(cfunc)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"exception view: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0


# --- public API -------------------------------------------------------------------------------------------
def _reset_caches() -> None:
    _fields.clear()
    _resolved.clear()
    _model.clear()
    _profile.clear()


def is_installed() -> bool:
    return _hooks is not None


def install() -> bool:
    """Hook Hex-Rays (idempotent: every call unhooks and hooks anew from a clean state)."""
    global _hooks
    if _hooks is not None:
        hxorder.detach("exn")
        _hooks = None
    _reset_caches()
    if not ida_hexrays.init_hexrays_plugin():
        log.warn("exception view: Hex-Rays is not available")
        return False
    hx_cmts.install()
    _hooks = _ExnHooks()
    if not hxorder.attach("exn", _hooks):
        _hooks = None
        return False
    try:
        repair_noreturn()
    except Exception as exc:  # the view still works without it
        log.error(f"exception view: noreturn repair: {type(exc).__name__}: {exc}")
    return True


def uninstall() -> None:
    global _hooks
    if _hooks is not None:
        hxorder.detach("exn")
        _hooks = None
    _reset_caches()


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
    """Action: switch the exception view on/off (persisted in the IDB)."""
    if is_installed():
        uninstall()
        _store(False)
        log.info("exception view: OFF")
    elif install():
        _store(True)
        log.info("exception view: ON")
    refresh_views()


def enable() -> bool:
    """Turn the view on and remember it (called by Identify All Units)."""
    if not install():
        return False
    _store(True)
    log.info("exception view: on")
    return True


__all__ = ["install", "uninstall", "is_installed", "toggle", "restore", "enable", "rewrite_cfunc", "exn_of"]
