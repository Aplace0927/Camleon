"""Ctree editing helpers shared by the Hex-Rays passes.

``cexpr_t.replace_by(new)`` leaks through IDAPython: the subtree it moves out is never freed, and
the types it references then show up as "Type info leak has been detected and fixed" lines when
the database closes (GUI test #4; 544 lines for one ``replace_by`` per call on a small sample).
:func:`replace` swaps instead, so the old subtree ends up in the Python-owned ``new`` and is freed
with it. ``new`` must be an expression Python owns (``cexpr_t(...)``, ``call_helper(...)``).
"""

from __future__ import annotations

try:  # Hex-Rays is optional
    import ida_hexrays
except ImportError:  # pragma: no cover
    ida_hexrays = None  # type: ignore[assignment]


def replace(dst: "ida_hexrays.cexpr_t", new: "ida_hexrays.cexpr_t") -> None:
    """Put ``new`` in place of ``dst`` (same effect as ``dst.replace_by(new)``, without the leak)."""
    dst.swap(new)


# --- dead statements (Phase 2 / L1) -----------------------------------------------------------------------------
class _VarRefs(ida_hexrays.ctree_visitor_t if ida_hexrays else object):  # type: ignore[misc]
    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.count: dict[int, int] = {}

    def visit_expr(self, e: "ida_hexrays.cexpr_t") -> int:
        if e.op == ida_hexrays.cot_var:
            self.count[e.v.idx] = self.count.get(e.v.idx, 0) + 1
        return 0


def var_refs(root: "ida_hexrays.cinsn_t") -> dict[int, int]:
    """How many times every local appears in the tree (a store target counts)."""
    v = _VarRefs()
    v.apply_to(root, None)
    return v.count


def remove_stmt(blk: "ida_hexrays.cblock_t", ins: "ida_hexrays.cinsn_t"):  # noqa: ANN201
    """Take ``ins`` out of ``blk``; returns a function that puts a copy back where it was, None when it
    could not be removed (a statement that carries a label is never removed)."""
    if ins.label_num != -1:
        return None
    items = list(blk)
    nxt = None
    for i, s in enumerate(items):
        if s.obj_id == ins.obj_id:
            nxt = items[i + 1] if i + 1 < len(items) else None
            break
    else:
        return None
    saved = ida_hexrays.cinsn_t(ins)
    if not blk.remove(ins):
        return None

    def undo() -> None:
        blk.insert(blk.end() if nxt is None else blk.find(nxt), saved)

    return undo


def unlist_var(cfunc: "ida_hexrays.cfunc_t", idx: int):  # noqa: ANN201
    """The local is no longer in the tree: clear its "used" flag so its declaration goes (``lvar_t.used`` is a
    plain bool in IDAPython). Returns a function that sets it again, None when nothing was done."""
    lvars = cfunc.get_lvars()
    if not 0 <= idx < len(lvars) or not lvars[idx].used or lvars[idx].is_arg_var or var_refs(cfunc.body).get(idx):
        return None
    lv = lvars[idx]
    lv.clear_used()
    return lv.set_used
