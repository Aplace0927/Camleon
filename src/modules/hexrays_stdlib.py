"""Stdlib calls by name in the pseudocode (Phase 2 / S1).

``camlStdlib__5e_139(a, b)`` is the Stdlib's ``( ^ )``. The call keeps its symbol (other views and the
user's own notes parse OCaml names) and gets a comment on its statement::

    v3 = camlStdlib__5e_139(a0, (value)&camlDemo_8);     // Stdlib.( ^ ) : string -> string -> string  (raises Invalid_argument)
    v4 = camlStdlib__List_map_270(f, l);                 // List.map : ('a -> 'b) -> 'a list -> 'b list

Only a direct call of a function the knowledge base knows (``src.core.stdlib_kb``) whose number of arguments is
the table's arity gets one. Comments go through ``hx_cmts.put`` (never over a user comment, N14). The pass is
part of the *Tag names* view (same toggle, no new view); ``enabled = False`` switches it off for the tests.
"""

from __future__ import annotations

import ida_hexrays
import ida_idaapi
import ida_name

from src.ida import hx_cmts, log
from src.modules import stdlib_names

enabled = True
_STATEMENTS = (
    ida_hexrays.cit_expr, ida_hexrays.cit_return, ida_hexrays.cit_if, ida_hexrays.cit_switch,
    ida_hexrays.cit_while, ida_hexrays.cit_do, ida_hexrays.cit_for,
)  # fmt: skip
_OWNER = "stdlib"


def _callee(call: ida_hexrays.cexpr_t) -> int | None:
    f = call.x
    while f.op == ida_hexrays.cot_cast:
        f = f.x
    return f.obj_ea if f.op == ida_hexrays.cot_obj else None


class _Calls(ida_hexrays.ctree_parentee_t):
    def __init__(self, cfunc: ida_hexrays.cfunc_t) -> None:
        super().__init__()
        self.cfunc = cfunc
        self.profile = stdlib_names.current_profile()
        self.notes: dict[tuple[int, int], list[str]] = {}

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op != ida_hexrays.cot_call:
            return 0
        ea = _callee(e)
        if ea is None:
            return 0
        kb = stdlib_names.entry_of(ea, self.profile, ida_name.get_name(ea) or "")
        if kb is None or e.a.size() != kb.arity:
            return 0
        for i in range(self.parents.size() - 1, -1, -1):
            it = self.parents[i]
            if it.is_expr():
                continue
            st = it.cinsn
            if st.op in _STATEMENTS:
                if st.ea == ida_idaapi.BADADDR:  # a tail call's ``return``: give it the call's address
                    st.ea = e.ea
                if st.ea != ida_idaapi.BADADDR:
                    text = stdlib_names.comment_text(kb, variant_note=False)
                    # an ``if`` / loop header takes its comment at ITP_BLOCK1 (ITP_SEMI would be an orphan)
                    itp = ida_hexrays.ITP_SEMI if st.op in (ida_hexrays.cit_expr, ida_hexrays.cit_return) \
                        else ida_hexrays.ITP_BLOCK1
                    notes = self.notes.setdefault((st.ea, itp), [])
                    if text not in notes:
                        notes.append(text)
            break
        return 0


def comment_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Comment the Stdlib calls of a finished function; returns how many comments were set."""
    if not enabled:
        return 0
    v = _Calls(cfunc)
    v.apply_to(cfunc.body, None)
    n = 0
    for (ea, itp), notes in v.notes.items():
        n += hx_cmts.put(cfunc, ea, itp, " | ".join(notes), _OWNER)
    return n


def safe_comment_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    try:
        return comment_cfunc(cfunc)
    except Exception as exc:  # noqa: BLE001 - never raise into Hex-Rays (contract C4)
        log.error(f"stdlib comments: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0
