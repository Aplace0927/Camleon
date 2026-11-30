"""Manual OCaml interpretations of individual Hex-Rays integer literals.

Anchors use the function-relative instruction address and original bit pattern.
Two eligible literals with the same address and bits are ambiguous and skipped.
"""

from __future__ import annotations

import ida_hexrays
import ida_idaapi
import ida_typeinf

from src.core import abi, values
from src.ida import ctree, log
from src.modules import hexrays_values as hv

_BAD = ida_idaapi.BADADDR
_MASK = (1 << (abi.WORD_SIZE * 8)) - 1
_VALUE_HELPERS = frozenset({"APPLY", "PARTIAL", "ml_add", "ml_sub", "ml_mul",
                            "ml_div", "ml_mod", "ml_neg", "Val_not"})
_ARITHMETIC = frozenset({
    ida_hexrays.cot_add, ida_hexrays.cot_sub, ida_hexrays.cot_mul,
    ida_hexrays.cot_sdiv, ida_hexrays.cot_udiv, ida_hexrays.cot_smod,
    ida_hexrays.cot_umod, ida_hexrays.cot_shl, ida_hexrays.cot_sshr,
    ida_hexrays.cot_ushr,
})
_ADDRESS = frozenset({
    ida_hexrays.cot_ref, ida_hexrays.cot_ptr, ida_hexrays.cot_idx,
    ida_hexrays.cot_memptr, ida_hexrays.cot_memref,
})
_ASSIGN = frozenset({ida_hexrays.cot_asg} | set(range(ida_hexrays.cot_asgbor, ida_hexrays.cot_asgumod + 1)))


def _literal(expr: ida_hexrays.cexpr_t) -> tuple[ida_hexrays.cexpr_t, int] | None:
    """Return the display node and its original OCaml word, including unary minus."""
    while expr.op == ida_hexrays.cot_cast:
        expr = expr.x
    if expr.op == ida_hexrays.cot_num:
        width = expr.type.get_size()
        if width <= 0 or width > abi.WORD_SIZE:
            return None
        if width < abi.WORD_SIZE and int(expr.numval()) & (1 << (width * 8 - 1)):
            return None  # sign extension of a narrow number is unknown here
        return expr, int(expr.numval()) & _MASK
    if expr.op == ida_hexrays.cot_neg and expr.x.op == ida_hexrays.cot_num:
        if expr.type.get_size() != abi.WORD_SIZE:
            return None
        return expr, -int(expr.x.numval()) & _MASK
    if (expr.op == ida_hexrays.cot_call and expr.x.op == ida_hexrays.cot_helper
            and expr.x.helper == "Val_long" and expr.a.size() == 1):
        arg = expr.a[0]
        while arg.op == ida_hexrays.cot_cast:
            arg = arg.x
        if arg.op == ida_hexrays.cot_num:
            k = int(arg.numval())
            width = arg.type.get_size()
            if width <= 0 or width > abi.WORD_SIZE or (width < abi.WORD_SIZE and k & (1 << (width * 8 - 1))):
                return None
        elif arg.op == ida_hexrays.cot_neg and arg.x.op == ida_hexrays.cot_num:
            if arg.type.get_size() <= 0 or arg.type.get_size() > abi.WORD_SIZE:
                return None
            k = -int(arg.x.numval())
        else:
            return None
        if not -(1 << (abi.WORD_SIZE * 8 - 2)) <= k < (1 << (abi.WORD_SIZE * 8 - 2)):
            return None
        return expr, (2 * k + 1) & _MASK
    return None


def _safe(node: ida_hexrays.cexpr_t, parents: list[ida_hexrays.cexpr_t]) -> bool:
    """Reject numeric roles that cannot be OCaml values, and writable locations."""
    if node.type.is_ptr():
        return False
    if node.op != ida_hexrays.cot_call:
        num = node.x if node.op == ida_hexrays.cot_neg else node
        if num.n.nf.type_name not in (None, "", abi.IMM_ENUM_NAME):
            return False  # preserve another enum's format
        if num.type.is_enum() and num.n.nf.type_name != abi.IMM_ENUM_NAME:
            return False
    child = node
    for parent in reversed(parents):
        if parent.op == ida_hexrays.cot_cast:
            if parent.type.is_ptr():
                return False
        elif parent.op in _ADDRESS or parent.op in _ARITHMETIC:
            return False
        elif parent.op in _ASSIGN and parent.x.obj_id == child.obj_id:
            return False
        elif parent.op == ida_hexrays.cot_call:
            if parent.x.obj_id == child.obj_id:
                return False
            if parent.x.op == ida_hexrays.cot_helper and getattr(parent.x, "helper", "") not in _VALUE_HELPERS:
                # Helper arguments include field indexes, allocation sizes and tag
                # metadata. Their numeric values are not OCaml words.
                return False
        child = parent
    return True


def literal_choices(expr: ida_hexrays.cexpr_t) -> list[str]:
    """Display names that preserve the selected literal's exact word."""
    lit = _literal(expr)
    if lit is None:
        return []
    _, word = lit
    out = ["Val_long"] if values.tagged_constant(word) is not None else []
    out.extend(name for name, value in values.imm_members() if value == word)
    return out


class _Scan(ida_hexrays.ctree_visitor_t):
    def __init__(self, cfunc: ida_hexrays.cfunc_t) -> None:
        super().__init__(ida_hexrays.CV_PARENTS)
        self.cfunc = cfunc
        self.groups: dict[tuple[int, int], list[ida_hexrays.cexpr_t]] = {}

    def visit_expr(self, expr: ida_hexrays.cexpr_t) -> int:
        if expr.op not in (ida_hexrays.cot_num, ida_hexrays.cot_neg, ida_hexrays.cot_call):
            return 0
        lit = _literal(expr)
        if lit is None or not literal_choices(expr):
            return 0
        if expr.op == ida_hexrays.cot_num:
            p = self.parent_expr()
            if p is not None and p.op == ida_hexrays.cot_neg:
                return 0
        parents = [it.cexpr for i in range(self.parents.size())
                   if (it := self.parents[i]) is not None and it.is_expr()]
        if not _safe(expr, parents):
            return 0
        ea = expr.ea
        if ea == _BAD:
            for i in range(self.parents.size() - 1, -1, -1):
                it = self.parents[i]
                if it is not None and not it.is_expr() and it.cinsn.ea != _BAD:
                    ea = it.cinsn.ea
                    break
        if ea != _BAD and ea >= self.cfunc.entry_ea:
            self.groups.setdefault((ea - self.cfunc.entry_ea, lit[1]), []).append(expr)
        return 0


def _scan(cfunc: ida_hexrays.cfunc_t) -> _Scan:
    scan = _Scan(cfunc)
    scan.apply_to(cfunc.body, None)
    return scan


def _anchor(key: tuple[int, int]) -> str:
    return f"{key[0]:X}:{key[1]:016X}"


def _matches_selection(candidate: ida_hexrays.cexpr_t, selected: ida_hexrays.cexpr_t) -> bool:
    while selected.op == ida_hexrays.cot_cast:
        selected = selected.x
    if candidate.obj_id == selected.obj_id:
        return True
    if candidate.op == ida_hexrays.cot_neg:
        return candidate.x.obj_id == selected.obj_id
    if candidate.op != ida_hexrays.cot_call:
        return False
    # Hex-Rays can place the cursor on the helper name, its integer argument,
    # or the minus sign. They all denote this one already-interpreted word.
    parts = [candidate.x, candidate.a[0]]
    arg = candidate.a[0]
    while arg.op == ida_hexrays.cot_cast:
        arg = arg.x
        parts.append(arg)
    if arg.op == ida_hexrays.cot_neg:
        parts.append(arg.x)
    return any(part.obj_id == selected.obj_id for part in parts)


def literal_selection(cfunc: ida_hexrays.cfunc_t,
                      expr: ida_hexrays.cexpr_t) -> tuple[str, list[str]] | None:
    """Resolve any cursor position of one safe literal to its anchor and choices."""
    for key, nodes in _scan(cfunc).groups.items():
        if len(nodes) != 1:
            continue  # identical literals at one address may swap on a later ctree
        candidate = nodes[0]
        if _matches_selection(candidate, expr):
            return _anchor(key), literal_choices(candidate)
    return None


def literal_anchor(cfunc: ida_hexrays.cfunc_t, expr: ida_hexrays.cexpr_t) -> str | None:
    """Stable anchor for this selected literal, or None when it is not safe to interpret."""
    selection = literal_selection(cfunc, expr)
    return selection[0] if selection is not None else None


def _replacement(node: ida_hexrays.cexpr_t, choice: str) -> ida_hexrays.cexpr_t | None:
    lit = _literal(node)
    if lit is None or choice not in literal_choices(node):
        return None
    _, word = lit
    if choice == "Val_long":
        if node.op == ida_hexrays.cot_call:
            return None  # already shown as Val_long(k)
        k = values.tagged_constant(word)
        if k is None:
            return None
        # The signed argument is a negation node when negative (Hex-Rays otherwise
        # prints a small negative constant as an unsigned hexadecimal number).
        num = ida_hexrays.cexpr_t()
        num.op = ida_hexrays.cot_num
        cn = ida_hexrays.cnumber_t(0)
        cn._value = abs(k)
        num.n = cn
        num.ea = node.ea
        num.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT64)
        if k < 0:
            arg = ida_hexrays.cexpr_t(ida_hexrays.cot_neg, num)
            arg.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT64)
            arg.ea = node.ea
        else:
            arg = num
        call = hv._call(node, choice, arg)
        if node.type.is_enum():
            call.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT64)
        return call
    if node.op == ida_hexrays.cot_call:
        new = ida_hexrays.cexpr_t()
        new.op = ida_hexrays.cot_num
        cn = ida_hexrays.cnumber_t(0)
        cn._value = word
        new.n = cn
        new.ea = node.ea
        new.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT64)
    else:
        new = ida_hexrays.cexpr_t(node)
    if hv.is_imm_num(new):
        new.n.nf.serial = values.imm_serial(choice)
    elif not hv.set_imm_enum(new, choice):
        return None
    return new


def apply_literal_hints(cfunc: ida_hexrays.cfunc_t, hints: dict[str, str]) -> int:
    """Apply anchored choices at CMAT_FINAL; roll back all changes on verification failure."""
    if not hints:
        return 0
    journal: list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]] = []
    try:
        scan = _scan(cfunc)
        for key, nodes in scan.groups.items():
            if len(nodes) != 1:
                continue
            node = nodes[0]
            choice = hints.get(_anchor(key))
            if choice is None:
                continue
            new = _replacement(node, choice)
            if new is None:
                continue
            ctree.replace(node, new)
            journal.append((node, new))
        if journal:
            cfunc.verify(ida_hexrays.ALLOW_UNUSED_LABELS, True)
    except Exception as exc:  # noqa: BLE001 - never raise into Hex-Rays
        while journal:
            dst, old = journal.pop()
            ctree.replace(dst, old)
        log.error(f"literal hints: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0
    return len(journal)
