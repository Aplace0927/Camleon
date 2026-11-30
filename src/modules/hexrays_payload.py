"""Payload accesses and special tags by kind in Hex-Rays pseudocode (Phase 2 / S9 part 2).

Part of the *Tag names* view (same toggle, hooks called from ``hexrays_tags``). Ctree changes at
``CMAT_FINAL``, journaled and verified like the match view's ``Val_long`` rewrite (a function that would
not verify keeps its plain ctree for the session)::

    8 * Wosize_val(s) - 1 - last byte  (the padding byte)   ->  caml_string_length(s)
    2 * (that) + 1                                           ->  Val_long(caml_string_length(s))
    *(double *)x                          (a boxed float)    ->  Double_val(x)
    *(double *)(x + 8k)                   (float array/record)->  Double_flat_field(x, k)
    *(double *)(x + 4 * i - 4)            (tagged index i)   ->  Double_flat_field(x, Long_val(i))
    caml_obj_tag(x) != 493                                   ->  caml_obj_tag(x) != Val_long(Lazy_tag)
    caml_obj_block(503, n)                                   ->  caml_obj_block(Val_long(Abstract_tag), n)
    Field(v, 0)  in the arm taken when Tag_val(v) == Forward_tag  ->  Forward_val(v)

and, as comments on the ``case`` labels of a switch over a tag (``Tag_val(x)`` or
``Long_val(caml_obj_tag(x))``): ``case 246LL: // Lazy_tag``.

Proof for each: the string length is the exact sequence ocamlopt emits for ``String.length`` /
``Bytes.length`` (``cmm_helpers.ml`` ``string_length``: ``(wosize * 8 - 1) - byte at the last index``) on
a variable that is the same in the size and in the byte load; a ``double`` load through a ``value`` is the
payload of a boxed float (offset 0) or a float array / all-float record (offset k): both spellings are the
same load (``Double_val(x)`` is ``Double_flat_field(x, 0)``), stores are left alone (a call is not an
lvalue); the tagged tag constants are those of the primitives whose result / argument is ``Val_int(tag)``
(``runtime/obj.c``). Needs the int view for ``Wosize_val`` (without it the raw ``>> 10`` stays).
"""

from __future__ import annotations

from typing import Any

import ida_hexrays

from src.core import abi, tags, values
from src.ida import ctree, hx_cmts, hxorder, log
from src.modules import hexrays_values as hv

STRING_LENGTH, DOUBLE_VAL, DOUBLE_FLAT_FIELD, FORWARD_VAL = (
    "caml_string_length", "Double_val", "Double_flat_field", "Forward_val",
)  # fmt: skip
LONG_VAL, TAG_VAL, WOSIZE_VAL, FIELD = "Long_val", "Tag_val", "Wosize_val", "Field"
_OBJ_TAG = "caml_obj_tag"
# primitives with a tagged-tag argument: name -> argument index (runtime/obj.c: caml_obj_block(tag, size),
# caml_obj_with_tag(tag, v), caml_obj_set_tag(v, tag))
_TAG_ARGS = {"caml_obj_block": 0, "caml_obj_with_tag": 0, "caml_obj_set_tag": 1}
FORWARD_TAG = abi.Tag.FORWARD.value
_unsafe: set[int] = set()
enabled = True


# --- small ctree readers -------------------------------------------------------------------------------
def _strip(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    return hv._strip(e)


def _name_of_call(e: ida_hexrays.cexpr_t) -> str:
    """Helper name or symbol name of a call (``Tag_val``, ``caml_obj_tag``)."""
    if e.op != ida_hexrays.cot_call:
        return ""
    h = hv._helper(e)
    return h or hv._callee_ea(e)[0]


def _arg(e: ida_hexrays.cexpr_t, i: int) -> ida_hexrays.cexpr_t | None:
    return _strip(e.a[i]) if e.op == ida_hexrays.cot_call and e.a.size() > i else None


def _tag_target(e: ida_hexrays.cexpr_t) -> int | None:
    """Variable ``x`` of a tag expression ``Tag_val(x)`` / ``Long_val(caml_obj_tag(x))`` (None: other)."""
    e = _strip(e)
    name = _name_of_call(e)
    inner = _arg(e, 0)
    if name == TAG_VAL and inner is not None and inner.op == ida_hexrays.cot_var:
        return inner.v.idx
    if name == LONG_VAL and inner is not None and _name_of_call(inner) == _OBJ_TAG:
        x = _arg(inner, 0)
        if x is not None and x.op == ida_hexrays.cot_var:
            return x.v.idx
    return None


# --- scanning ---------------------------------------------------------------------------------------------
class _Scan(ida_hexrays.ctree_visitor_t):
    def __init__(self, cfunc: ida_hexrays.cfunc_t) -> None:
        super().__init__(ida_hexrays.CV_PARENTS)
        self.cfunc = cfunc
        c = hv._Collect()
        c.apply_to(cfunc.body, None)
        self.defs, self.bad = c.defs, c.bad
        self.consumed: set[int] = set()  # obj_id of nodes inside a match already taken
        self.strlens: list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t, bool]] = []  # node, base, tagged
        self.doubles: list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t, Any]] = []  # node, base var, index
        self.tagnums: list[ida_hexrays.cexpr_t] = []  # number nodes holding Val_int(special tag)
        self.last_vars: set[int] = set()  # locals that held ``8 * Wosize_val(s) - 1`` (the last byte index)

    # -- String.length --------------------------------------------------------------------------------
    def _single_def(self, e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
        """The only assigned value of a local that is never modified otherwise (else ``e`` itself)."""
        e = _strip(e)
        if e.op == ida_hexrays.cot_var and e.v.idx not in self.bad and len(self.defs.get(e.v.idx, ())) == 1:
            lv = self.cfunc.get_lvars()[e.v.idx]
            if not lv.is_arg_var:
                return _strip(self.defs[e.v.idx][0])
        return e

    def _last_index_of(self, e: ida_hexrays.cexpr_t) -> int | None:
        """Variable ``s`` when ``e`` is ``8 * Wosize_val(s) - 1`` (also through a local assigned once)."""
        e = self._single_def(e)
        if e.op != ida_hexrays.cot_sub or not hv._is_num(e.y, 1):
            return None
        m = _strip(e.x)
        if m.op == ida_hexrays.cot_mul:
            a, b = (m.x, m.y) if hv._is_num(m.y, abi.WORD_SIZE) else (m.y, m.x)
            if not hv._is_num(b, abi.WORD_SIZE):
                return None
            w = _strip(a)
        elif m.op == ida_hexrays.cot_shl and hv._is_num(m.y, 3):
            w = _strip(m.x)
        else:
            return None
        s = _arg(w, 0)
        if _name_of_call(w) == WOSIZE_VAL and s is not None and s.op == ida_hexrays.cot_var:
            return s.v.idx
        return None

    def _same_index(self, a: ida_hexrays.cexpr_t, b: ida_hexrays.cexpr_t) -> bool:
        a, b = _strip(a), _strip(b)
        if a.op == ida_hexrays.cot_var and b.op == ida_hexrays.cot_var:
            return a.v.idx == b.v.idx
        return a.dstr() == b.dstr()

    def _strlen(self, e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t | None:
        """The string variable of ``last_index - *(u8 *)(s + last_index)``, else None."""
        if e.op != ida_hexrays.cot_sub:
            return None
        last, load = _strip(e.x), _strip(e.y)
        if load.op != ida_hexrays.cot_ptr or load.type.get_size() != 1:
            return None
        addr = _strip(load.x)
        if addr.op != ida_hexrays.cot_add:
            return None
        base = None
        for b, i in ((_strip(addr.x), addr.y), (_strip(addr.y), addr.x)):
            if b.op == ida_hexrays.cot_var and self._same_index(i, last):
                base = b
                break
        if base is None:
            return None
        s = self._last_index_of(last)
        if s is None or s != base.v.idx:
            return None
        if last.op == ida_hexrays.cot_var:
            self.last_vars.add(last.v.idx)
        return base

    # -- visiting -------------------------------------------------------------------------------------
    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        try:
            if e.obj_id in self.consumed:
                return 0
            op = e.op
            if op == ida_hexrays.cot_add:
                inner = self._tagged_inner(e)
                if inner is not None and (base := self._strlen(inner)) is not None:
                    self.strlens.append((e, base, True))
                    self.consumed.add(inner.obj_id)
            elif op == ida_hexrays.cot_sub and (base := self._strlen(e)) is not None:
                self.strlens.append((e, base, False))
            elif op == ida_hexrays.cot_ptr and e.type.is_double():
                self._double(e)
            elif op in hv._REL_OPS:
                self._tag_compare(e)
            elif op == ida_hexrays.cot_call:
                self._tag_args(e)
        except Exception as exc:  # noqa: BLE001 - never raise into Hex-Rays
            log.error(f"payload: {type(exc).__name__}: {exc} (expression left unchanged)")
        return 0

    @staticmethod
    def _tagged_inner(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t | None:
        """``X`` of ``2 * X + 1``."""
        for a, b in ((e.x, e.y), (e.y, e.x)):
            if hv._is_num(b, 1):
                m = _strip(a)
                if m.op == ida_hexrays.cot_mul:
                    for c, k in ((m.x, m.y), (m.y, m.x)):
                        if hv._is_num(k, 2):
                            return _strip(c)
                if m.op == ida_hexrays.cot_shl and hv._is_num(m.y, 1):
                    return _strip(m.x)
        return None

    # -- doubles ---------------------------------------------------------------------------------------
    def _double(self, e: ida_hexrays.cexpr_t) -> None:
        p = self.parent_expr()
        if p is not None and p.x.obj_id == e.obj_id and (p.op in hv._Collect._ASSIGN or p.op in (
            ida_hexrays.cot_asg, ida_hexrays.cot_ref,
        )):  # a store target / an address: a call is not an lvalue, leave it
            return
        addr = _strip(e.x)
        if addr.op == ida_hexrays.cot_var:
            if not self._is_value(addr):
                return  # a ``double *`` local (a freshly allocated float box): the store side
            self.doubles.append((e, addr, 0))
        elif addr.op == ida_hexrays.cot_add:  # x + 8k
            b, n = _strip(addr.x), hv._num(addr.y)
            if b.op == ida_hexrays.cot_var and n is not None and self._is_value(b):
                off = int(n.numval())
                if off % 8 == 0 and 0 < off < 1 << 20:
                    self.doubles.append((e, b, off // 8))
        elif addr.op == ida_hexrays.cot_sub and hv._is_num(addr.y, 4):  # x + 4 * i - 4: element (i - 1) / 2
            s = _strip(addr.x)
            if s.op != ida_hexrays.cot_add:
                return
            for b, m in ((_strip(s.x), _strip(s.y)), (_strip(s.y), _strip(s.x))):
                if b.op == ida_hexrays.cot_var and self._is_value(b) and m.op == ida_hexrays.cot_mul:
                    for i, c in ((m.x, m.y), (m.y, m.x)):
                        if hv._is_num(c, 4):
                            self.doubles.append((e, b, _strip(i)))
                            return

    def _is_value(self, v: ida_hexrays.cexpr_t) -> bool:
        """A word-sized non-pointer variable (an OCaml ``value``), not a typed pointer."""
        return not v.type.is_ptr() and v.type.get_size() == abi.WORD_SIZE

    # -- tag constants -----------------------------------------------------------------------------------
    def _tag_compare(self, e: ida_hexrays.cexpr_t) -> None:
        for val, const in ((e.x, e.y), (e.y, e.x)):
            n = hv._num(const)
            if n is not None and _name_of_call(_strip(val)) == _OBJ_TAG:
                self._tag_num(n)
                return

    def _tag_args(self, e: ida_hexrays.cexpr_t) -> None:
        i = _TAG_ARGS.get(_name_of_call(e))
        if i is not None and e.a.size() > i and (n := hv._num(e.a[i])) is not None:
            self._tag_num(n)

    def _tag_num(self, n: ida_hexrays.cexpr_t) -> None:
        k = values.tagged_constant(int(n.numval()))
        if k is not None and tags.is_special_tag(k):
            self.tagnums.append(n)


def _long_val_of(template: ida_hexrays.cexpr_t, e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    return hv._call(template, LONG_VAL, ida_hexrays.cexpr_t(e))


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Apply the rewrites of the module docstring; returns how many nodes were replaced."""
    ea = cfunc.entry_ea
    if not (enabled and hv.structural) or ea in _unsafe:
        return 0
    from src.modules import hexrays_tags

    journal: list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]] = []
    err = ""
    try:
        sc = _Scan(cfunc)
        sc.apply_to(cfunc.body, None)
        for num in sc.tagnums:  # Val_long(<tag name>)
            k = values.tagged_constant(int(num.numval()))
            assert k is not None
            inner = hv._k_num(num, k)
            hexrays_tags.set_tag_enum(inner, tags.enum_serial(k))
            call = hv._call(num, hv.VAL_LONG, inner)
            ctree.replace(num, call)
            journal.append((num, call))
        dead_candidates = set(sc.last_vars)
        for node, base, tagged in sc.strlens:
            length = hv._call(node, STRING_LENGTH, ida_hexrays.cexpr_t(base))
            new = hv._call(node, hv.VAL_LONG, length) if tagged else length
            ctree.replace(node, new)
            journal.append((node, new))
        nonzero = {b.v.idx for _, b, i in sc.doubles if not (isinstance(i, int) and i == 0)}
        for node, base, idx in sc.doubles:
            if isinstance(idx, int) and idx == 0 and base.v.idx not in nonzero:
                call = hv._call(node, DOUBLE_VAL, ida_hexrays.cexpr_t(base))
            else:
                cargs = ida_hexrays.carglist_t()
                a0 = ida_hexrays.carg_t()
                a0.assign(ida_hexrays.cexpr_t(base))
                cargs.push_back(a0)
                a1 = ida_hexrays.carg_t()
                a1.assign(hv._k_num(node, idx) if isinstance(idx, int) else _long_val_of(node, idx))
                cargs.push_back(a1)
                call = ida_hexrays.call_helper(node.type, cargs, DOUBLE_FLAT_FIELD)
                call.ea = node.ea
            ctree.replace(node, call)
            journal.append((node, call))
        journal += _forward_val(cfunc)
        if journal:
            try:
                cfunc.verify(ida_hexrays.ALLOW_UNUSED_LABELS, True)
            except Exception:  # noqa: BLE001  (RuntimeError = an INTERR)
                err = "the rewritten ctree failed verification"
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        log.error(f"payload: {err} in function 0x{ea:X}")
    if not err and journal:
        try:
            _drop_dead_assignments(cfunc, dead_candidates)
        except Exception as exc:  # noqa: BLE001 - cosmetic: the statement just stays
            log.debug(f"payload: dead assignment kept: {type(exc).__name__}: {exc}")
    if err:
        while journal:
            dst, old = journal.pop()
            ctree.replace(dst, old)
        _unsafe.add(ea)
        log.debug(f"payload: {err}; function 0x{ea:X} left plain")
        return 0
    return len(journal)


class _Refs(ida_hexrays.ctree_visitor_t):
    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.count: dict[int, int] = {}

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op == ida_hexrays.cot_var:
            self.count[e.v.idx] = self.count.get(e.v.idx, 0) + 1
        return 0


class _DeadFinder(ida_hexrays.ctree_visitor_t):
    def __init__(self, candidates: set[int], counts: dict[int, int]) -> None:
        super().__init__(ida_hexrays.CV_PARENTS)
        self.candidates, self.counts = candidates, counts
        self.found: list[tuple[ida_hexrays.cblock_t, ida_hexrays.cinsn_t]] = []

    def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
        if ins.op == ida_hexrays.cit_expr and ins.cexpr.op == ida_hexrays.cot_asg:
            x = _strip(ins.cexpr.x)
            parent = self.parent_insn()
            if (
                x.op == ida_hexrays.cot_var and x.v.idx in self.candidates and self.counts.get(x.v.idx) == 1
                and parent is not None and parent.op == ida_hexrays.cit_block
            ):  # fmt: skip
                self.found.append((parent.cblock, ins))
        return 0


def _drop_dead_assignments(cfunc: ida_hexrays.cfunc_t, candidates: set[int]) -> None:
    """``v1 = 8 * Wosize_val(s) - 1;`` whose only use was the string length just replaced: remove the statement."""
    if not candidates:
        return
    refs = _Refs()
    refs.apply_to(cfunc.body, None)
    finder = _DeadFinder(candidates, refs.count)
    finder.apply_to(cfunc.body, None)
    for blk, ins in finder.found:
        idx = _strip(ins.cexpr.x).v.idx
        undo = ctree.remove_stmt(blk, ins)
        if undo is None:
            continue
        # its declaration goes too (``__int64 v1; // rbx`` left over from the removed index)
        unlisted = ctree.unlist_var(cfunc, idx)
        try:
            cfunc.verify(ida_hexrays.ALLOW_UNUSED_LABELS, True)
        except Exception:  # noqa: BLE001 - put the statement and the declaration back
            if unlisted is not None:
                unlisted()
            undo()


# --- Forward_val -------------------------------------------------------------------------------------------
class _Arm(ida_hexrays.ctree_visitor_t):
    """``Field(x, 0)`` of the variable ``x`` (or of a variable assigned once from it) inside one arm."""

    def __init__(self, root: int, alias: dict[int, int]) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.root, self.alias = root, alias
        self.found: list[ida_hexrays.cexpr_t] = []

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if _name_of_call(e) == FIELD and e.a.size() == 2 and hv._is_num(e.a[1], 0):
            v = _strip(e.a[0])
            if v.op == ida_hexrays.cot_var and self.alias.get(v.v.idx, v.v.idx) == self.root:
                self.found.append(e)
        return 0


class _Statements(ida_hexrays.ctree_visitor_t):
    def __init__(self, cfunc: ida_hexrays.cfunc_t) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        c = hv._Collect()
        c.apply_to(cfunc.body, None)
        self.alias: dict[int, int] = {}  # a local assigned once from another local (a cast copy) -> that local
        for idx, ds in c.defs.items():
            if idx not in c.bad and len(ds) == 1 and not cfunc.get_lvars()[idx].is_arg_var:
                s = _strip(ds[0])
                if s.op == ida_hexrays.cot_var:
                    self.alias[idx] = s.v.idx
        self.arms: list[tuple[int, ida_hexrays.cinsn_t]] = []

    def _forward_compare(self, e: ida_hexrays.cexpr_t) -> tuple[int, bool] | None:
        """``(variable, True when the arm taken is the one for Forward_tag)`` of ``Tag_val(x) == / != 250``."""
        if e.op not in (ida_hexrays.cot_eq, ida_hexrays.cot_ne):
            return None
        for val, const in ((e.x, e.y), (e.y, e.x)):
            n = hv._num(const)
            x = _tag_target(val)
            if n is not None and x is not None and int(n.numval()) == FORWARD_TAG:
                return x, e.op == ida_hexrays.cot_eq
        return None

    def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
        if ins.op == ida_hexrays.cit_if:
            r = self._forward_compare(_strip(ins.cif.expr))
            if r is not None:
                x, then_is_forward = r
                arm = ins.cif.ithen if then_is_forward else ins.cif.ielse
                if arm is not None:
                    self.arms.append((x, arm))
        elif ins.op == ida_hexrays.cit_switch:
            x = _tag_target(ins.cswitch.expr)
            if x is not None:
                for c in ins.cswitch.cases:
                    if [int(v) for v in c.values] == [FORWARD_TAG]:
                        self.arms.append((x, c))
        return 0


def _forward_val(cfunc: ida_hexrays.cfunc_t) -> list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]]:
    st = _Statements(cfunc)
    st.apply_to(cfunc.body, None)
    out: list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]] = []
    for x, arm in st.arms:
        a = _Arm(st.alias.get(x, x), st.alias)
        a.apply_to(arm, None)
        for node in a.found:
            call = hv._call(node, FORWARD_VAL, ida_hexrays.cexpr_t(_strip(node.a[0])))
            ctree.replace(node, call)
            out.append((node, call))
    return out


# --- case labels -------------------------------------------------------------------------------------------
def comment_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Tag names on the ``case`` labels of a switch over a tag (names are final at ``print_func``):
    ``case 246LL: // Lazy_tag`` for ``Tag_val(x)`` / ``Long_val(caml_obj_tag(x))``, and
    ``case 493LL: // Val_long(Lazy_tag)`` for the tagged result of ``caml_obj_tag(x)``."""
    if not (enabled and hv.structural):
        return 0
    c = hv._Collect()
    c.apply_to(cfunc.body, None)

    def is_obj_tag_result(e: ida_hexrays.cexpr_t) -> bool:
        e = _strip(e)
        if _name_of_call(e) == _OBJ_TAG:
            return True
        if e.op == ida_hexrays.cot_var and e.v.idx not in c.bad and len(c.defs.get(e.v.idx, ())) == 1:
            return _name_of_call(_strip(c.defs[e.v.idx][0])) == _OBJ_TAG
        return False

    class V(ida_hexrays.ctree_visitor_t):
        def __init__(self) -> None:
            super().__init__(ida_hexrays.CV_FAST)
            self.n = 0

        def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
            if ins.op != ida_hexrays.cit_switch:
                return 0
            tagged = is_obj_tag_result(ins.cswitch.expr)
            if not tagged and _tag_target(ins.cswitch.expr) is None:
                return 0
            for case in ins.cswitch.cases:
                for v in case.values:
                    k = values.tagged_constant(int(v)) if tagged else int(v)
                    if k is None or not tags.is_special_tag(k):
                        continue
                    name = tags.tag_name(k)
                    text = f"Val_long({name})" if tagged else str(name)
                    self.n += hx_cmts.put(cfunc, ins.ea, ida_hexrays.ITP_CASE | int(v), text, "payload")
            return 0

    v = V()
    v.apply_to(cfunc.body, None)
    return v.n


class PayloadHooks(ida_hexrays.Hexrays_Hooks):
    """Registered with ``hxorder`` under ``"payload"``: it must run after the passes that decide how a
    call or a load is spelled (infer, ccall, regs), so it is hooked right after ``cmts`` (first)."""

    def print_func(self, cfunc: ida_hexrays.cfunc_t, vp: Any) -> int:
        try:
            comment_cfunc(cfunc)
        except Exception as exc:  # noqa: BLE001 - never raise into Hex-Rays
            log.error(f"payload: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0

    def maturity(self, cfunc: ida_hexrays.cfunc_t, new_maturity: int) -> int:
        if new_maturity != ida_hexrays.CMAT_FINAL:
            return 0
        try:
            rewrite_cfunc(cfunc)
        except Exception as exc:  # noqa: BLE001
            log.error(f"payload: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0


_hooks: PayloadHooks | None = None


def install() -> bool:
    """Hook (idempotent). Called by the tag view's ``install``: the passes share its toggle."""
    global _hooks
    _unsafe.clear()
    if _hooks is not None:
        hxorder.detach("payload")
        _hooks = None
    _hooks = PayloadHooks()
    if not hxorder.attach("payload", _hooks):
        _hooks = None
        return False
    return True


def uninstall() -> None:
    global _hooks
    if _hooks is not None:
        hxorder.detach("payload")
        _hooks = None


__all__ = ["rewrite_cfunc", "comment_cfunc", "install", "uninstall"]
