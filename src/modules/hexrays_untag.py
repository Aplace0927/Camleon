"""Display OCaml tagged ints as ints in Hex-Rays pseudocode (WP2.5).

Ctree <-> IR adapter plus a ``Hexrays_Hooks`` subclass. All reasoning is in ``src.core.untag``
(pure, unit tested). The pass runs at ``CMAT_FINAL`` and only rewrites / annotates expressions of
the *displayed* ctree: it never touches microcode, lvar types or lvar names, so it coexists with
the other Hex-Rays passes (WP2.3 register typing, WP4.4 microcode views).

* Toggle action ``Edit/Camleon/Toggle OCaml int view`` (default OFF, persisted in the netnode
  store under ``"hexrays_untag"``); API ``install() / uninstall() / is_installed()``.
* Variables are candidates only when their type is the plugin's ``value`` typedef (parameters
  of OCaml functions after Identify / prototypes), so run Identify first.
* Notation: ``ml_add(x, y)``, ``Val_long(k)``, ``Long_val(x)``, ``Is_long(v)``, ``Field(a, i)``
  ... (see ``src.core.untag``). The result is *pseudocode*, not compilable C.
"""

from __future__ import annotations

from typing import Any

import ida_hexrays
import ida_idaapi
import ida_typeinf
import ida_ua

from src.core import abi
from src.core import untag as core
from src.ida import hxorder
from src.ida import ctree, log
from src.modules import program

BADADDR = ida_idaapi.BADADDR
STORE_KEY = "hexrays_untag"
VALUE_TYPE = "value"

_hooks: _UntagHooks | None = None
_extra_params: tuple[int, int] | None = None
# functions whose rewrite did not pass Hex-Rays' verification (N7): left untouched from then on
_unsafe: set[int] = set()


# --- type helpers --------------------------------------------------------------------------
def _is_value_type(tif: ida_typeinf.tinfo_t) -> bool:
    return tif.dstr() == VALUE_TYPE or tif.get_type_name() == VALUE_TYPE


def _is_int_type(tif: ida_typeinf.tinfo_t) -> bool:
    return tif.is_integral() or tif.is_bool() or _is_value_type(tif)


def _tinfo(name: str) -> ida_typeinf.tinfo_t:
    tif = ida_typeinf.tinfo_t()
    if tif.get_named_type(ida_typeinf.get_idati(), name):
        return tif
    return ida_typeinf.tinfo_t(ida_typeinf.BT_INT64 if name != "int" else ida_typeinf.BT_INT)


# --- ctree -> IR -----------------------------------------------------------------------------
_BIN = {
    ida_hexrays.cot_add: "+", ida_hexrays.cot_sub: "-", ida_hexrays.cot_mul: "*",
    ida_hexrays.cot_shl: "<<", ida_hexrays.cot_sshr: ">>", ida_hexrays.cot_ushr: ">>>",
    ida_hexrays.cot_band: "&", ida_hexrays.cot_bor: "|", ida_hexrays.cot_xor: "^",
    ida_hexrays.cot_sdiv: "/", ida_hexrays.cot_udiv: "u/",
    ida_hexrays.cot_smod: "%", ida_hexrays.cot_umod: "u%",
    ida_hexrays.cot_eq: "==", ida_hexrays.cot_ne: "!=",
    ida_hexrays.cot_slt: "<", ida_hexrays.cot_sle: "<=", ida_hexrays.cot_sgt: ">",
    ida_hexrays.cot_sge: ">=", ida_hexrays.cot_ult: "u<", ida_hexrays.cot_ule: "u<=",
    ida_hexrays.cot_ugt: "u>", ida_hexrays.cot_uge: "u>=",
    ida_hexrays.cot_land: "&&", ida_hexrays.cot_lor: "||",
}
_BIN_REV = {v: k for k, v in _BIN.items()}
_BOOL_OPS = set(core.CMP_OPS) | {"&&", "||"}


def _num_value(e: ida_hexrays.cexpr_t) -> int:
    size = e.type.get_size()
    v = e.numval()
    if size and size < 8:
        v &= (1 << (8 * size)) - 1
    bits = 8 * size if size else 64
    if e.type.is_signed() and v >= 1 << (bits - 1):
        v -= 1 << bits
    elif size == 8 and v >= 1 << 63 and not e.type.is_unsigned():
        v -= 1 << 64
    return v


def _is_domain_reg(lv: ida_hexrays.lvar_t) -> bool:
    """The variable living in ``r14`` (``Caml_state``): see ``abi.DOMAIN_STATE_REG``."""
    if not lv.is_reg_var():
        return False
    return ida_hexrays.get_mreg_name(lv.get_reg1(), abi.WORD_SIZE) == abi.DOMAIN_STATE_REG


def extra_params_range() -> tuple[int, int]:
    """Byte range of ``extra_params`` in the domain state of the IDB's OCaml version."""
    global _extra_params
    if _extra_params is None:
        from src.modules import symbol  # local: avoids loading symbol when only the API is used

        off = symbol.detect_idb_profile().domain_state.extra_params
        _extra_params = (off, off + abi.NUM_EXTRA_PARAMS * abi.WORD_SIZE)
    return _extra_params


class _Converter:
    """Builds the IR of one ctree expression, remembering which ctree node each IR node is."""

    def __init__(self, cfunc: ida_hexrays.cfunc_t, local_hints: dict[int, str] | None = None):
        self.lvars = cfunc.get_lvars()
        self.local_hints = local_hints or {}
        self.origin: dict[int, ida_hexrays.cexpr_t] = {}
        self.seen: set[int] = set()  # obj_id of every ctree node that became part of the IR
        self._keep: list[Any] = []

    def _reg(self, ir: Any, e: ida_hexrays.cexpr_t) -> Any:
        self.origin[id(ir)] = e
        self._keep.append(ir)
        return ir

    def _atom(self, e: ida_hexrays.cexpr_t, kind: str, key: Any = None) -> core.Atom:
        return self._reg(core.Atom(kind, key), e)

    def kind_of(self, tif: ida_typeinf.tinfo_t) -> str:
        if _is_value_type(tif):
            return core.K_VALUE
        if tif.is_ptr():
            return core.K_PTR
        if tif.is_integral() and tif.get_size() == abi.WORD_SIZE:
            return core.K_WORD
        return core.K_OTHER

    def conv(self, e: ida_hexrays.cexpr_t) -> Any:
        self.seen.add(e.obj_id)
        op = e.op
        if op == ida_hexrays.cot_num:
            return self._reg(core.Num(_num_value(e)), e)
        if op == ida_hexrays.cot_var:
            lv = self.lvars[e.v.idx]
            hinted = self.local_hints.get(e.v.idx)
            if _is_domain_reg(lv):
                kind = core.K_DOMAIN
            elif hinted == "tagged":
                kind = core.K_VALUE
            elif hinted == "raw":
                kind = core.K_RAW
            else:
                kind = core.K_VALUE if _is_value_type(lv.tif) else (
                    core.K_PTR if lv.tif.is_ptr() else core.K_OTHER)
            return self._atom(e, kind, ("v", e.v.idx))
        if op == ida_hexrays.cot_call:
            if e.x.op == ida_hexrays.cot_helper:
                # value-typed helpers (APPLY/PARTIAL of the closure view) read like typed calls,
                # whichever hook ran first (WP2.1: order independence)
                return self._atom(e, core.K_WORD if self.kind_of(e.type) == core.K_VALUE else core.K_OTHER)
            kind = self.kind_of(e.type)
            return self._atom(e, core.K_WORD if kind == core.K_VALUE else kind)
        if op == ida_hexrays.cot_cast:
            tif = e.type
            if tif.is_ptr():
                return self._reg(core.Cast(self.conv(e.x), tif.get_size(), True), e)
            if _is_int_type(tif) and (_is_int_type(e.x.type) or e.x.type.is_ptr()):
                return self._reg(core.Cast(self.conv(e.x), tif.get_size(), False), e)
            return self._atom(e, core.K_OTHER)
        if op == ida_hexrays.cot_ptr:
            t = e.type
            if _is_int_type(t) or t.is_ptr() or t.is_floating():
                return self._reg(core.Load(self.conv(e.x), e.ptrsize or t.get_size(),
                                           t.is_floating()), e)
            return self._atom(e, core.K_OTHER)
        if op in _BIN:
            if e.type.is_ptr() or e.x.type.is_ptr() or e.y.type.is_ptr():
                return self._atom(e, core.K_PTR)  # typed pointer arithmetic: scaled by Hex-Rays
            if op in (ida_hexrays.cot_mul, ida_hexrays.cot_add, ida_hexrays.cot_sub,
                      ida_hexrays.cot_shl, ida_hexrays.cot_sshr, ida_hexrays.cot_ushr) \
                    and not (_is_int_type(e.x.type) and _is_int_type(e.y.type)):
                return self._atom(e, core.K_OTHER)
            return self._reg(core.Bin(_BIN[op], self.conv(e.x), self.conv(e.y)), e)
        if op == ida_hexrays.cot_neg and _is_int_type(e.type):
            return self._reg(core.Un("-", self.conv(e.x)), e)
        if op == ida_hexrays.cot_lnot:
            return self._reg(core.Un("!", self.conv(e.x)), e)
        if _is_value_type(e.type):  # e.g. a typed field `Caml_state->extra_params[0]`
            return self._atom(e, core.K_WORD)
        return self._atom(e, core.K_PTR if e.type.is_ptr() else core.K_OTHER)


def _valid_local_hints(cfunc: ida_hexrays.cfunc_t, hints: dict[int, str]) -> dict[int, str]:
    """Ignore stale hints on non-word or pointer locals before they become proof."""
    lvars = cfunc.get_lvars()
    return {idx: kind for idx, kind in hints.items()
            if isinstance(idx, int) and 0 <= idx < len(lvars)
            and kind in ("tagged", "raw")
            and not _is_domain_reg(lvars[idx])
            and not lvars[idx].tif.is_ptr()
            and lvars[idx].tif.get_size() == abi.WORD_SIZE
            and (_is_value_type(lvars[idx].tif) or lvars[idx].tif.is_integral())}


# --- IR -> ctree -----------------------------------------------------------------------------
class _Builder:
    def __init__(self, cfunc: ida_hexrays.cfunc_t, conv: _Converter, env: core.Env):
        self.cfunc = cfunc
        self.conv = conv
        self.env = env
        self.value_t = _tinfo(VALUE_TYPE)
        self.i64_t = _tinfo("__int64")
        self.int_t = _tinfo("int")
        self.double_t = ida_typeinf.tinfo_t(ida_typeinf.BT_FLOAT | ida_typeinf.BTMT_DOUBLE)
        self.u64_t = ida_typeinf.tinfo_t(ida_typeinf.BT_INT64 | ida_typeinf.BTMT_USIGNED)

    def _unsigned(self, x: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
        """Hex-Rays verifies that unsigned operators get unsigned operands."""
        if x.type.is_unsigned():
            return x
        c = ida_hexrays.cexpr_t(ida_hexrays.cot_cast, x)
        c.type = self.u64_t
        return c

    def _origin(self, ir: Any) -> ida_hexrays.cexpr_t | None:
        seen = 0
        while seen < 64:
            o = self.conv.origin.get(id(ir))
            if o is not None:
                return o
            nxt = self.env.derived.get(id(ir))
            if nxt is None:
                return None
            ir = nxt
            seen += 1
        return None

    def _stem(self, ir: Any) -> ida_hexrays.cexpr_t | None:
        """The ctree node ``ir`` stems from: directly, through ``derived``, or through the
        expression a rewrite rule fired on."""
        for _ in range(64):
            o = self._origin(ir)
            if o is not None:
                return o
            nxt = self.env.source.get(id(ir))
            if nxt is None:
                break
            ir = nxt
        return None

    def _ea(self, ir: Any, ea: int) -> int:
        """Address of a rebuilt node: that of the ctree node it stems from, else ``ea`` (the root's)."""
        o = self._stem(ir)
        return o.ea if o is not None and o.ea != ida_idaapi.BADADDR else ea

    def _fit(self, old: ida_hexrays.cexpr_t, new: ida_hexrays.cexpr_t, ea: int) -> ida_hexrays.cexpr_t:
        """``new`` stands where ``old`` stood: a pointer slot (operand of ``*`` / a cast) must
        keep a pointer-typed operand, e.g. ``**(T **)p`` once the inner load became ``Field(..)``
        (INTERR 50717)."""
        if old.type.is_ptr() and not new.type.is_ptr():
            cast = ida_hexrays.cexpr_t(ida_hexrays.cot_cast, new)
            cast.type = old.type
            cast.ea = new.ea if new.ea != BADADDR else ea
            return cast
        return new

    def build(self, ir: Any, ea: int) -> ida_hexrays.cexpr_t:
        if isinstance(ir, core.Call):
            args = ida_hexrays.carglist_t()
            for a in ir.args:
                carg = ida_hexrays.carg_t()
                carg.assign(self.build(a, ea))
                args.push_back(carg)
            tif = {core.R_VALUE: self.value_t,
                   core.R_RAW: self.u64_t if ir.name in (core.TAG_VAL, core.HD_VAL,
                                                         core.WOSIZE_VAL) else self.i64_t,
                   core.R_BOOL: self.int_t}[ir.ret]
            if ir.name == core.DOUBLE_FLAT_FIELD:  # compared / assigned as a double (INTERR 50709)
                tif = self.double_t
            call = ida_hexrays.call_helper(tif, args, ir.name)
            call.ea = self._ea(ir, ea)
            return call
        if isinstance(ir, core.Num):
            num = ida_hexrays.make_num(ir.value & ((1 << 64) - 1), self.cfunc, self._ea(ir, ea))
            num.type = self.int_t if -(1 << 31) <= ir.value < (1 << 31) else self.i64_t
            return num
        orig = self._origin(ir)
        if isinstance(ir, core.Atom):
            assert orig is not None
            return ida_hexrays.cexpr_t(orig)
        if isinstance(ir, core.Bin):
            x, y = self.build(ir.a, ea), self.build(ir.b, ea)
            if ir.op in core.UNSIGNED_REL or ir.op in ("u/", "u%", ">>>"):
                x, y = self._unsigned(x), (y if ir.op == ">>>" else self._unsigned(y))
            out = ida_hexrays.cexpr_t(_BIN_REV[ir.op], x, y)
            out.type = self.int_t if ir.op in _BOOL_OPS else self.i64_t
            out.ea = self._ea(ir, ea)
            if x.type.is_floating() or y.type.is_floating() or (orig is not None and orig.exflags & ida_hexrays.EXFL_FPOP):
                out.exflags |= ida_hexrays.EXFL_FPOP  # `*d > Double_flat_field(..)` stays a float compare (INTERR 50709)
            return out
        if isinstance(ir, core.Un):
            x = self.build(ir.a, ea)
            if orig is not None:
                out = ida_hexrays.cexpr_t(orig)
                ctree.replace(out.x, self._fit(out.x, x, ea))
                return out
            out = ida_hexrays.cexpr_t(ida_hexrays.cot_neg if ir.op == "-" else ida_hexrays.cot_lnot, x)
            out.type = self.i64_t
            out.ea = self._ea(ir, ea)
            return out
        if isinstance(ir, (core.Load, core.Cast)):
            assert orig is not None
            out = ida_hexrays.cexpr_t(orig)
            ctree.replace(out.x, self._fit(
                out.x, self.build(ir.addr if isinstance(ir, core.Load) else ir.a, ea), ea))
            return out
        raise TypeError(f"cannot build {ir!r}")


# --- the hook --------------------------------------------------------------------------------
def _context(visitor: ida_hexrays.ctree_visitor_t, e: ida_hexrays.cexpr_t) -> str:
    """Context of an IR root: a condition of if/while/do/for/?: or a plain value."""
    parent = visitor.parent_expr() if hasattr(visitor, "parent_expr") else None
    if parent is not None:
        if parent.op == ida_hexrays.cot_tern and parent.x.obj_id == e.obj_id:
            return core.COND
        return core.VAL
    ins = visitor.parent_insn()
    if ins is not None:
        if ins.op in (ida_hexrays.cit_if, ida_hexrays.cit_while, ida_hexrays.cit_do):
            return core.COND
        if ins.op == ida_hexrays.cit_for and ins.cfor.expr.obj_id == e.obj_id:
            return core.COND
    return core.VAL


def _is_lvalue_operand(visitor: ida_hexrays.ctree_visitor_t, e: ida_hexrays.cexpr_t) -> bool:
    """``e`` is the target of an assignment or ++/--: it must not become a helper call."""
    parent = visitor.parent_expr()
    if parent is None:
        return False
    op = parent.op
    if not (
        ida_hexrays.cot_asg <= op <= ida_hexrays.cot_asgumod
        or ida_hexrays.cot_postinc <= op <= ida_hexrays.cot_predec
    ):
        return False
    return bool(parent.x.obj_id == e.obj_id)


# One entry per expression swapped into the live ctree: ``(dst, old)``; after ``dst.swap(new)``
# the ``new`` object holds the previous content of ``dst``, so swapping again undoes the change.
_Journal = list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]]


def _swap_in(journal: _Journal, dst: ida_hexrays.cexpr_t, new: ida_hexrays.cexpr_t) -> None:
    ctree.replace(dst, new)
    journal.append((dst, new))


def _undo(journal: _Journal) -> None:
    while journal:
        dst, old = journal.pop()
        ctree.replace(dst, old)


class _Collect(ida_hexrays.ctree_visitor_t):
    """Pass 1: IR roots, and ``dst = src`` copies between ``value`` variables."""

    def __init__(self, cfunc: ida_hexrays.cfunc_t, local_hints: dict[int, str]):
        super().__init__(ida_hexrays.CV_PARENTS)
        self.covered: set[int] = set()
        self.conv = _Converter(cfunc, local_hints)
        self.roots: list[tuple[Any, str]] = []
        self.copies: list[tuple[Any, Any]] = []

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op == ida_hexrays.cot_asg and e.x.op == ida_hexrays.cot_var:
            y = e.y
            while y.op == ida_hexrays.cot_cast:
                y = y.x
            if y.op == ida_hexrays.cot_var:
                self.copies.append((("v", e.x.v.idx), ("v", y.v.idx)))
        if e.obj_id not in self.covered:
            before = set(self.conv.seen)
            ir = self.conv.conv(e)
            self.covered |= self.conv.seen - before
            self.roots.append((ir, _context(self, e)))
        return 0


class _Apply(ida_hexrays.ctree_visitor_t):
    """Pass 2: rewrite every IR root whose IR changes."""

    def __init__(self, cfunc: ida_hexrays.cfunc_t, proven: frozenset,
                 local_hints: dict[int, str], journal: _Journal):
        super().__init__(ida_hexrays.CV_PARENTS)
        self.cfunc = cfunc
        self.proven = proven
        self.local_hints = local_hints
        self.journal = journal
        self.count = 0
        self.covered: set[int] = set()

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.obj_id in self.covered:
            return 0
        if _is_lvalue_operand(self, e):  # WP2.1: `*(p + i) = v` must stay assignable (INTERR 50708)
            return 0
        conv = _Converter(self.cfunc, self.local_hints)
        ir = conv.conv(e)
        env = core.Env(proven=self.proven, extra_params=extra_params_range())
        res = core.rewrite(ir, env, _context(self, e))
        if res is not ir:
            ea = e.ea
            new = _Builder(self.cfunc, conv, env).build(res, ea)
            if e.type.is_ptr() and not new.type.is_ptr():
                # `p = *(value **)(a + 8 * i)`: the replacement stands in a pointer slot (INTERR 50698)
                cast = ida_hexrays.cexpr_t(ida_hexrays.cot_cast, new)
                cast.type = e.type
                cast.ea = ea
                new = cast
            _swap_in(self.journal, e, new)
            self.count += 1
        else:
            self.covered |= conv.seen
        return 0


def _is_qword_int_to_float(lo: int, hi: int) -> bool:
    """A ``cvtsi2sd/ss xmm, r64|m64`` among the instructions in ``[lo, hi]``: ``float_of_int``'s
    integer is 64 bits wide. (The ctree cast sits at the instruction that consumes the result,
    the conversion itself a few instructions earlier, so the whole span is searched.)"""
    if BADADDR in (lo, hi) or lo > hi or hi - lo > 0x80:
        return False
    ea = lo
    while ea <= hi:
        insn = ida_ua.insn_t()
        n = ida_ua.decode_insn(insn, ea)
        if n <= 0:
            return False
        if ida_ua.print_insn_mnem(ea).lower().lstrip("v").startswith("cvtsi2s"):
            op = insn.ops[1]
            return op.type != ida_ua.o_void and op.dtype == ida_ua.dt_qword
        ea += n
    return False


class _FloatConv(ida_hexrays.ctree_visitor_t):
    """``(double)(int)x`` -> ``(double)x`` when ``x`` is 64-bit and the source is ``cvtsi2sdq``.

    Hex-Rays types the integer operand of its int->float conversion as ``int`` whatever the width
    of the source register, which prints a truncation that the machine code does not perform
    (GUI test #4: ``float_of_int (w * h)``). Applies to every ocamlopt int->float conversion, so
    it needs no OCaml-specific reasoning; the width comes from the instruction itself.
    """

    def __init__(self, journal: _Journal) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.journal = journal
        self.count = 0

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op != ida_hexrays.cot_cast or not e.type.is_floating():
            return 0
        mid = e.x
        if mid.op != ida_hexrays.cot_cast or not mid.type.is_integral() or mid.type.get_size() >= abi.WORD_SIZE:
            return 0
        src = mid.x
        if not src.type.is_integral() or src.type.get_size() != abi.WORD_SIZE:
            return 0
        if not _is_qword_int_to_float(min(src.ea, e.ea), max(src.ea, e.ea)):
            return 0
        _swap_in(self.journal, mid, ida_hexrays.cexpr_t(src))
        self.count += 1
        return 0


def fix_int_to_float(cfunc: ida_hexrays.cfunc_t, journal: _Journal | None = None) -> int:
    """Drop Hex-Rays' bogus ``(int)`` in 64-bit int->float conversions; returns the number fixed."""
    v = _FloatConv([] if journal is None else journal)
    v.apply_to(cfunc.body, None)
    return v.count


def _passes_verification(cfunc: ida_hexrays.cfunc_t) -> bool:
    """Would Hex-Rays accept this ctree? (``cfunc_t.verify`` raises on INTERR 506xx/507xx.)"""
    try:
        cfunc.verify(ida_hexrays.ALLOW_UNUSED_LABELS, True)
    except Exception:  # noqa: BLE001  (RuntimeError "Unknown exception" = an INTERR)
        return False
    return True


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Rewrite one decompiled function in place; returns the number of replaced expressions.

    Safety net (N7): the rewritten ctree is verified; when Hex-Rays would reject it (INTERR at
    the end of decompilation) every replacement is undone, the function keeps its plain ctree
    and its address is remembered so later decompilations do not try again.
    """
    ea = cfunc.entry_ea
    if ea in _unsafe:
        return 0
    journal: _Journal = []
    err = ""
    count = 0
    try:
        count = fix_int_to_float(cfunc, journal)
        from src.modules import value_hints  # lazy: only read hints when the int view runs

        local_hints = _valid_local_hints(cfunc, value_hints.local_hints(cfunc))
        col = _Collect(cfunc, local_hints)
        col.apply_to(cfunc.body, None)
        hinted_tagged = {("v", idx) for idx, kind in local_hints.items() if kind == "tagged"}
        proven = core.infer_proven(col.roots, col.copies, extra_params=extra_params_range()) | hinted_tagged
        app = _Apply(cfunc, proven, local_hints, journal)
        app.apply_to(cfunc.body, None)
        count += app.count
        if journal and not _passes_verification(cfunc):
            err = "the rewritten ctree failed verification"
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        log.error(f"untag: {err} in function 0x{ea:X}")
    if err:
        _undo(journal)
        _unsafe.add(ea)
        log.debug(f"untag: {err}; function 0x{ea:X} left without the int view")
        return 0
    return count


class _UntagHooks(ida_hexrays.Hexrays_Hooks):
    def maturity(self, cfunc: ida_hexrays.cfunc_t, new_maturity: int) -> int:
        if new_maturity != ida_hexrays.CMAT_FINAL:
            return 0
        try:
            rewrite_cfunc(cfunc)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"untag: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0


# --- public API ------------------------------------------------------------------------------
def is_installed() -> bool:
    return _hooks is not None


class _LiteralHooks(ida_hexrays.Hexrays_Hooks):
    def maturity(self, cfunc: ida_hexrays.cfunc_t, new_maturity: int) -> int:
        if new_maturity == ida_hexrays.CMAT_FINAL:
            try:
                from src.modules import value_hints

                hints = value_hints.literal_hints(cfunc)
                if hints:
                    from src.modules.hexrays_literal_hints import apply_literal_hints

                    apply_literal_hints(cfunc, hints)
            except Exception as exc:
                log.error(f"literal interpretation at 0x{cfunc.entry_ea:X}: {exc}")
        return 0


def retry_function(ea: int) -> None:
    """Retry integer rewriting after the analyst changes a hint for this function."""
    _unsafe.discard(ea)


def install() -> bool:
    global _hooks, _extra_params
    if _hooks is not None:
        return True
    _extra_params = None
    _unsafe.clear()
    if not ida_hexrays.init_hexrays_plugin():
        log.warn("untag: Hex-Rays is not available")
        return False
    from src.modules import value_hints

    value_hints.clear_cache()
    _hooks = _UntagHooks()
    if not hxorder.attach("int", _hooks):
        _hooks = None
        return False
    if not hxorder.attach("manual_literals", _LiteralHooks()):
        hxorder.detach("int")
        _hooks = None
        return False
    return True


def uninstall() -> None:
    global _hooks
    if _hooks is not None:
        from src.modules import value_hints

        hxorder.detach("manual_literals")
        hxorder.detach("int")
        value_hints.clear_cache()
        _hooks = None


def _stored() -> bool:
    return bool(program.load_store().get(STORE_KEY, False))


def _store(flag: bool) -> None:
    program.save_store({**program.load_store(), STORE_KEY: bool(flag)})


def restore() -> None:
    """Re-install the hook when the IDB had the view enabled (call after the database opens)."""
    if _stored():
        install()


def refresh_views() -> None:
    """Re-decompile open pseudocode views so the toggle shows immediately."""
    from src.ida import hexrays_views

    hexrays_views.refresh_all()


def toggle() -> None:
    """Action: switch the OCaml int view on/off (persisted in the IDB)."""
    if is_installed():
        uninstall()
        _store(False)
        log.info("OCaml int view: OFF")
    elif install():
        _store(True)
        log.info("OCaml int view: ON")
    refresh_views()


__all__ = ["install", "uninstall", "is_installed", "toggle", "restore", "rewrite_cfunc"]
