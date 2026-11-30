"""Pattern matching on variants as structure in Hex-Rays pseudocode (Phase 2 / S3).

ocamlopt compiles ``match x with ...`` on a variant into ``Is_long(x)`` tests (constant
constructors are immediates), ``switch (Long_val(x))`` / compares among the constants and
``switch (Tag_val(x))`` / compares among the block constructors, followed by ``Field(x, i)`` loads
in each case. Constructor *names* are not in the binary (no ``.cmt``), so this view recovers the
structure and prints it::

    // match a0: constant ctors {0, >=1}; blocks: tag 0 (arity 1), tag 1 (arity 2), tag 2 (arity 3), tag 3
    switch ( Tag_val(a0) )
    {
      case 0uLL:                        // block tag 0, arity 1
        ...

The reasoning (a per-variable set of still-possible kinds / constants / tags narrowed along
``if`` / ``switch`` branches, the summary text) is ``src.core.match``; this module reads the
ctree (raw forms ``x & 1``, ``*(u8 *)(x - 8)``, ``x >> 1`` as well as the int view's ``Is_long`` /
``Tag_val`` / ``Long_val`` and the field view's ``Field``) and writes

* a block comment (``ITP_BLOCK1``, printed before the statement) on the first ``if`` / ``switch``
  that tests a variable: the cases it distinguishes and the arity read in each;
* a comment on every ``case`` label of such a switch (``ITP_CASE``): ``block tag 2, arity 3``;
* ``x == 3`` -> ``x == Val_long(1)`` for a variable proven to be a variant (a strong test of it
  exists in the function): the constant constructor number instead of the tagged immediate.

Evidence rule (N15, ``src.core.match.proves_variant``): a variable is a variant scrutinee only if
it is tested with ``Is_long`` / ``Is_block`` (``x & 1``), read with ``Tag_val`` (a header byte), or
dispatched with a ``switch`` on ``Tag_val(x)`` / ``Long_val(x)`` (a jump table over constants; an
``int`` match compiles the same, so this one is kept as before). Compares of ``Long_val(x)`` /
``x == 2k+1`` (``if n > 3``, ``if n = 0``) are plain int arithmetic: they never prove anything alone,
they only add detail to a variable something else proved. No evidence: no summary, no case label, no
``Val_long`` rewrite. ``record`` notes need field reads and no test, they never fire on ints.

String matches (S3b, ``src.modules.hexrays_strconst``) ride on the same hooks: the 64-bit word constants of
``match s with "foo" -> ..`` become ``STR8("foo")`` at ``CMAT_FINAL`` and get a summary / whole-string comment at
``print_func`` (merged with the comments of this module).

The comments are set at ``print_func`` (names are final then, whatever the order of the views);
only the ``Val_long`` rewrite is a ctree change (at ``CMAT_FINAL``, journaled and verified like the
int view's: a function that would not verify keeps its plain ctree). Nothing is persisted per
function: our comments go through ``src.ida.hx_cmts.put`` (N14), which keeps them out of the
user's saved comments and never overwrites a user comment. Toggle ``Edit/Camleon/Toggle match view``
(store key ``"match_view"``); API ``install() / uninstall() / is_installed() / toggle() /
restore() / enable()``.
"""

from __future__ import annotations

from typing import Any

import ida_hexrays
import ida_idaapi
import ida_typeinf

from src.core import abi
from src.core import match as core
from src.ida import hxorder
from src.ida import ctree, hx_cmts, log
from src.modules import hexrays_fields, program

STORE_KEY = "match_view"
FIELD, OP_VAL = "Field", "Op_val"
IS_LONG, IS_BLOCK, TAG_VAL, LONG_VAL, VAL_LONG = "Is_long", "Is_block", "Tag_val", "Long_val", "Val_long"
BADADDR = ida_idaapi.BADADDR

_hooks: _MatchHooks | None = None
_unsafe: set[int] = set()  # functions whose Val_long rewrite did not verify (kept plain)

_CMP = {
    ida_hexrays.cot_eq: "eq", ida_hexrays.cot_ne: "ne",
    ida_hexrays.cot_slt: "lt", ida_hexrays.cot_ult: "lt", ida_hexrays.cot_sle: "le", ida_hexrays.cot_ule: "le",
    ida_hexrays.cot_sgt: "gt", ida_hexrays.cot_ugt: "gt", ida_hexrays.cot_sge: "ge", ida_hexrays.cot_uge: "ge",
}  # fmt: skip
_ASSIGN = frozenset({
    ida_hexrays.cot_asg, ida_hexrays.cot_asgadd, ida_hexrays.cot_asgsub, ida_hexrays.cot_asgmul,
    ida_hexrays.cot_asgsshr, ida_hexrays.cot_asgushr, ida_hexrays.cot_asgshl, ida_hexrays.cot_asgbor,
    ida_hexrays.cot_asgxor, ida_hexrays.cot_asgband, ida_hexrays.cot_postinc, ida_hexrays.cot_postdec,
    ida_hexrays.cot_preinc, ida_hexrays.cot_predec,
})  # fmt: skip
_JUMPS = frozenset({
    ida_hexrays.cit_return, ida_hexrays.cit_goto, ida_hexrays.cit_break, ida_hexrays.cit_continue,
})  # fmt: skip
_MAX_PATH = 8


def _plain_vk(idx: int) -> tuple[int, int]:
    return idx, 0


_vk = _plain_vk  # variable index -> key of its *current value* (set by _Walk while it runs)


# --- ctree reading -----------------------------------------------------------------------------------
def _strip(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    while e.op == ida_hexrays.cot_cast:
        e = e.x
    return e


def _num(e: ida_hexrays.cexpr_t) -> int | None:
    """Constant value of a number (or of ``Val_long(k)``: 2k+1), seen through casts."""
    e = _strip(e)
    if e.op == ida_hexrays.cot_num:
        return int(e.numval())
    if _helper(e) == VAL_LONG and e.a.size() == 1:
        k = _num(e.a[0])
        return None if k is None else 2 * k + 1
    return None


def _helper(e: ida_hexrays.cexpr_t) -> str:
    return e.x.helper if e.op == ida_hexrays.cot_call and e.x.op == ida_hexrays.cot_helper else ""


Path = tuple[tuple[int, int], tuple[int, ...]]  # ((variable index, version), field indexes)


def parse_path(e: ida_hexrays.cexpr_t) -> Path | None:
    """``(var, (i, j))`` when ``e`` is ``var`` or ``Field(var, i, j)`` (helper or raw loads)."""
    e = _strip(e)
    if e.op == ida_hexrays.cot_var:
        return _vk(e.v.idx), ()
    h = _helper(e)
    if h == FIELD and e.a.size() >= 2:
        base = parse_path(e.a[0])
        idx = [_num(e.a[i]) for i in range(1, e.a.size())]
        if base is None or None in idx or len(base[1]) + len(idx) > _MAX_PATH:
            return None
        return base[0], base[1] + tuple(idx)  # type: ignore[arg-type]
    if e.op == ida_hexrays.cot_idx and _helper(_strip(e.x)) == OP_VAL and _strip(e.x).a.size() == 1:
        base = parse_path(_strip(e.x).a[0])
        k = _num(e.y)
        if base is None or k is None or len(base[1]) >= _MAX_PATH:
            return None
        return base[0], base[1] + (k,)
    if e.op in (ida_hexrays.cot_ptr, ida_hexrays.cot_idx):
        acc = hexrays_fields.field_access(e)
        if acc is None:
            return None
        base = parse_path(acc[0])
        if base is None or len(base[1]) >= _MAX_PATH:
            return None
        return base[0], base[1] + (acc[1],)
    return None


def _tag_path(e: ida_hexrays.cexpr_t) -> Path | None:
    """The block whose tag ``e`` reads: ``Tag_val(x)`` or the raw byte ``*(u8 *)(x - 8)``."""
    e = _strip(e)
    if _helper(e) == TAG_VAL and e.a.size() == 1:
        return parse_path(e.a[0])
    if e.op == ida_hexrays.cot_ptr and e.type.get_size() == 1:
        p = _strip(e.x)
        if p.op == ida_hexrays.cot_sub and _num(p.y) == abi.HEADER_SIZE:
            return parse_path(p.x)
    return None


def _long_path(e: ida_hexrays.cexpr_t) -> tuple[Path, bool] | None:
    """``(x, weak)`` for ``Long_val(x)`` (strong) or the raw ``x >> 1`` (weak: plain arithmetic too)."""
    e = _strip(e)
    if _helper(e) == LONG_VAL and e.a.size() == 1:
        p = parse_path(e.a[0])
        return (p, False) if p else None
    if e.op in (ida_hexrays.cot_sshr, ida_hexrays.cot_ushr) and _num(e.y) == 1:
        p = parse_path(e.x)
        return (p, True) if p else None
    return None


def _low_bit_path(e: ida_hexrays.cexpr_t) -> Path | None:
    """``x`` of ``x & 1``."""
    e = _strip(e)
    if e.op == ida_hexrays.cot_band and _num(e.y) == 1:
        return parse_path(e.x)
    if e.op == ida_hexrays.cot_band and _num(e.x) == 1:
        return parse_path(e.y)
    return None


def _truthy(e: ida_hexrays.cexpr_t) -> Any:
    """Condition of ``if (e)`` for a bare expression ``e``."""
    e = _strip(e)
    h = _helper(e)
    if h in (IS_LONG, IS_BLOCK) and e.a.size() == 1:
        p = parse_path(e.a[0])
        return None if p is None else ("atom", p, core.Check("is_long", "eq" if h == IS_LONG else "ne"))
    tp = _tag_path(e)
    if tp is not None:
        return ("atom", tp, core.Check("tag", "ne", 0))
    lp = _long_path(e)
    if lp is not None:
        return ("atom", lp[0], core.Check("long", "ne", 0, lp[1]))
    bp = _low_bit_path(e)
    if bp is not None:
        return ("atom", bp, core.Check("is_long", "eq"))
    return None


def cond_of(e: ida_hexrays.cexpr_t) -> Any:
    """The condition tree (``src.core.match``) of a boolean expression, None when not about a variant."""
    e = _strip(e)
    op = e.op
    if op == ida_hexrays.cot_lnot:
        c = cond_of(e.x)
        return None if c is None else ("not", c)
    if op in (ida_hexrays.cot_land, ida_hexrays.cot_lor):
        parts = [cond_of(e.x), cond_of(e.y)]
        return ("and" if op == ida_hexrays.cot_land else "or", parts)
    if op in _CMP:
        return _cmp_cond(e, _CMP[op])
    return _truthy(e)


def _cmp_cond(e: ida_hexrays.cexpr_t, op: str) -> Any:
    lhs, rhs = _strip(e.x), _strip(e.y)
    if _num(lhs) is not None and _num(rhs) is None:
        lhs, rhs, op = rhs, lhs, core.Check("tag", op).swapped().op
    k = _num(rhs)
    if k is None:
        return None
    tp = _tag_path(lhs)
    if tp is not None:
        return ("atom", tp, core.Check("tag", op, k))
    lp = _long_path(lhs)
    if lp is not None:
        return ("atom", lp[0], core.Check("long", op, k, lp[1]))
    bp = _low_bit_path(lhs)
    if bp is not None and k == 0 and op in ("eq", "ne"):  # (x & 1) != 0
        return ("atom", bp, core.Check("is_long", "eq" if op == "ne" else "ne"))
    p = parse_path(lhs)
    c = core.val_long_index(k)
    if p is not None and c is not None and op in ("eq", "ne"):
        return ("atom", p, core.Check("long", op, c, True))
    return None


def _terminates(ins: ida_hexrays.cinsn_t) -> bool:
    """Control never falls through the end of ``ins``."""
    op = ins.op
    if op in _JUMPS:
        return True
    if op == ida_hexrays.cit_block:
        last = None
        for s in ins.cblock:
            last = s
        return last is not None and _terminates(last)
    if op == ida_hexrays.cit_if:
        return ins.cif.ielse is not None and _terminates(ins.cif.ithen) and _terminates(ins.cif.ielse)
    return False


class _Assigned(ida_hexrays.ctree_visitor_t):
    """How often every variable is assigned below a statement, and the ``v = w`` copies."""

    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.count: dict[int, int] = {}

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op in _ASSIGN and _strip(e.x).op == ida_hexrays.cot_var:
            v = _strip(e.x).v.idx
            self.count[v] = self.count.get(v, 0) + 1
        return 0


# --- the walk ---------------------------------------------------------------------------------------------
class _ExprScan(ida_hexrays.ctree_visitor_t):
    """Field loads and candidate constant compares of one expression, with short-circuit narrowing."""

    def __init__(self, walk: _Walk, env: core.Env) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.walk = walk
        self.env = env

    def _sub(self, e: ida_hexrays.cexpr_t, env: core.Env) -> None:
        _ExprScan(self.walk, env).apply_to_exprs(e, None)

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        op = e.op
        if op in (ida_hexrays.cot_land, ida_hexrays.cot_lor):
            self._sub(e.x, self.env)
            t, f = core.split(cond_of(e.x), self.env)
            self._sub(e.y, dict(t if op == ida_hexrays.cot_land else f))
            self.prune_now()
        elif op == ida_hexrays.cot_tern:
            self._sub(e.x, self.env)
            t, f = core.split(cond_of(e.x), self.env)
            self._sub(e.y, dict(t))
            self._sub(e.z, dict(f))
            self.prune_now()
        elif op in _ASSIGN:
            lhs = _strip(e.x)
            if lhs.op != ida_hexrays.cot_var:
                self.walk.lhs.add(e.x.obj_id)  # a store target is not a load of the scrutinee
                self.walk.lhs.add(lhs.obj_id)
                return 0
            if op in (ida_hexrays.cot_asg,):
                self._sub(e.y, self.env)  # the right side sees the old value
            self.walk.assign(lhs.v.idx, _strip(e.y) if op == ida_hexrays.cot_asg else None)
            self.prune_now()
        elif op in (ida_hexrays.cot_call, ida_hexrays.cot_ptr, ida_hexrays.cot_idx):
            if e.obj_id not in self.walk.lhs:
                self.walk.note_loads(e, self.env)
        elif op in (ida_hexrays.cot_eq, ida_hexrays.cot_ne):
            self.walk.note_compare(e)
        return 0


class _Walk:
    """Walks the statements of one function with the narrowed state of every variable."""

    def __init__(self, cfunc: ida_hexrays.cfunc_t) -> None:
        self.cfunc = cfunc
        self.tb = core.Table()
        self.cands: list[tuple[ida_hexrays.cexpr_t, core.Key, int]] = []  # (num node, key, constant index)
        self.switches: list[tuple[ida_hexrays.cinsn_t, core.Key, str, list[tuple[int, ...]]]] = []
        self.lhs: set[int] = set()  # obj_ids of store targets
        self.version: dict[int, int] = {}  # variable -> number of assignments seen so far
        self.alias: dict[int, tuple[int, int]] = {}  # variable assigned once from another -> that key
        self.count: dict[int, int] = {}
        self.origin: dict[int, Path] = {}  # variable -> path of the first value assigned to it (``Field(a0, 1)``)
        self.fresh = 0  # last version handed out (unique over the function: sibling branches never collide)

    def _bump(self, idx: int) -> None:
        self.fresh += 1
        self.version[idx] = self.fresh
        self.alias.pop(idx, None)

    def _snap(self) -> tuple[dict, dict]:
        return dict(self.version), dict(self.alias)

    def _restore(self, snap: tuple[dict, dict]) -> None:
        self.version, self.alias = dict(snap[0]), dict(snap[1])

    def _merge(self, a: tuple[dict, dict], b: tuple[dict, dict]) -> None:
        """After an ``if``: a variable the two branches left different is a new value."""
        self._restore(a)
        for v in set(a[0]) | set(b[0]):
            if a[0].get(v) != b[0].get(v) or a[1].get(v) != b[1].get(v):
                self._bump(v)

    def vk(self, idx: int) -> tuple[int, int]:
        return self.alias.get(idx) or (idx, self.version.get(idx, 0))

    def assign(self, idx: int, rhs: ida_hexrays.cexpr_t | None) -> None:
        """``idx = rhs`` was seen: a copy of a variable made once keeps its source's identity,
        any other assignment makes ``idx`` a new value."""
        if rhs is not None and idx not in self.origin and (p := parse_path(rhs)) is not None and p[0][0] != idx:
            self.origin[idx] = p
        if rhs is not None and rhs.op == ida_hexrays.cot_var and self.count.get(idx) == 1 and rhs.v.idx != idx:
            self.alias[idx] = self.vk(rhs.v.idx)
        else:
            self._bump(idx)

    def run(self) -> _Walk:
        global _vk
        a = _Assigned()
        a.apply_to(self.cfunc.body, None)
        self.count = a.count
        _vk = self.vk
        try:
            self.stmt(self.cfunc.body, {})
        finally:
            _vk = _plain_vk
        return self

    # expressions ---------------------------------------------------------------------------------------
    def expr(self, e: ida_hexrays.cexpr_t, env: core.Env) -> None:
        if e.op != ida_hexrays.cot_empty:
            _ExprScan(self, env).apply_to_exprs(e, None)

    def note_loads(self, e: ida_hexrays.cexpr_t, env: core.Env) -> None:
        if e.op == ida_hexrays.cot_call and _helper(e) != FIELD:
            return
        p = parse_path(e)
        if p is None:
            return
        var, path = p
        for j in range(len(path)):
            self.tb.note_access((var, path[:j]), env, path[j])

    def note_compare(self, e: ida_hexrays.cexpr_t) -> None:
        lhs, rhs = _strip(e.x), _strip(e.y)
        if rhs.op != ida_hexrays.cot_num:
            lhs, rhs = rhs, lhs
        if rhs.op != ida_hexrays.cot_num or lhs.op == ida_hexrays.cot_num:
            return
        c = core.val_long_index(int(rhs.numval()))
        p = parse_path(lhs)
        if p is not None and c is not None and c < 64 and _tag_path(lhs) is None:
            self.cands.append((rhs, p, c))

    # statements ----------------------------------------------------------------------------------------
    def stmt(self, ins: ida_hexrays.cinsn_t, env: core.Env) -> core.Env:
        op = ins.op
        if op == ida_hexrays.cit_block:
            for s in ins.cblock:
                env = self.stmt(s, env)
            return env
        if op == ida_hexrays.cit_expr:
            self.expr(ins.cexpr, env)
        elif op == ida_hexrays.cit_return:
            self.expr(ins.creturn.expr, env)
        elif op == ida_hexrays.cit_if:
            return self.if_(ins, env)
        elif op == ida_hexrays.cit_switch:
            return self.switch(ins, env)
        elif op in (ida_hexrays.cit_for, ida_hexrays.cit_while, ida_hexrays.cit_do):
            return self.loop(ins, env)
        return env

    def if_(self, ins: ida_hexrays.cinsn_t, env: core.Env) -> core.Env:
        c = ins.cif
        cond = cond_of(c.expr)
        self.tb.note_cond(cond, ins)
        self.expr(c.expr, env)
        t, f = core.split(cond, env)
        snap = self._snap()
        out_t = self.stmt(c.ithen, dict(t))
        vt = self._snap()
        self._restore(snap)
        has_else = c.ielse is not None
        out_f = self.stmt(c.ielse, dict(f)) if has_else else dict(f)
        vf = self._snap()
        tt = _terminates(c.ithen)
        ft = has_else and _terminates(c.ielse)
        if tt and not ft:
            return out_f  # the versions of the else branch are current
        if ft and not tt:
            self._restore(vt)
            return out_t
        if tt and ft:
            return dict(f)
        self._merge(vt, vf)
        return core.join_env(out_t, out_f)

    def _forget(self, ins: ida_hexrays.cinsn_t) -> None:
        """Values assigned inside a loop / switch are new values afterwards."""
        a = _Assigned()
        a.apply_to(ins, None)
        for v in a.count:
            self._bump(v)

    def loop(self, ins: ida_hexrays.cinsn_t, env: core.Env) -> core.Env:
        self._forget(ins)
        op = ins.op
        if op == ida_hexrays.cit_for:
            c = ins.cfor
            self.expr(c.init, env)
            self.expr(c.expr, env)
            self.expr(c.step, env)
            self.stmt(c.body, dict(env))
        elif op == ida_hexrays.cit_while:
            self.expr(ins.cwhile.expr, env)
            self.stmt(ins.cwhile.body, dict(env))
        else:
            self.stmt(ins.cdo.body, dict(env))
            self.expr(ins.cdo.expr, env)
        return env

    def switch(self, ins: ida_hexrays.cinsn_t, env: core.Env) -> core.Env:
        sw = ins.cswitch
        self.expr(sw.expr, env)
        cases = [tuple(int(v) for v in c.values) for c in sw.cases]
        key, what = None, ""
        tp = _tag_path(sw.expr)
        lp = _long_path(sw.expr)
        if tp is not None:
            key, what = tp, "tag"
        elif lp is not None and not lp[1]:
            key, what = lp[0], "long"
        if key is not None:
            self.tb.note_switch(key, what, cases, ins)
            self.switches.append((ins, key, what, cases))
        snap = self._snap()
        for c, vals in zip(sw.cases, cases):
            self._restore(snap)
            cenv = dict(env)
            if key is not None:
                n = core.N_TAGS if what == "tag" else core.N_LONGS
                mask = sum(1 << v for v in vals if 0 <= v < n)
                if not vals:  # default: everything the other cases did not take
                    mask = ((1 << n) - 1) & ~sum(1 << v for vs in cases for v in vs if 0 <= v < n)
                r = core.State(core.KIND_BLOCK, core.ALL_LONGS, mask) if what == "tag" \
                    else core.State(core.KIND_LONG, mask, core.ALL_TAGS)  # fmt: skip
                cenv[key] = cenv.get(key, core.TOP).meet(r)
            self.stmt(c, cenv)
        self._forget(ins)
        return env


# --- the two passes ----------------------------------------------------------------------------------------
class _Used(ida_hexrays.ctree_visitor_t):
    """The variables that appear in the tree (the ones the declarations list)."""

    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.vars: set[int] = set()

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op == ida_hexrays.cot_var:
            self.vars.add(e.v.idx)
        return 0


def _var_name(cfunc: ida_hexrays.cfunc_t, key: core.Key, walk: _Walk | None = None,
              used: set[int] | None = None) -> str:
    """Name of a scrutinee: its variable, or - when that variable is not in the tree, a temporary the
    declarations do not list - the expression it was loaded from (``Field(a0, 1)``)."""
    var, path = key[0][0], key[1]
    seen = 0
    while walk is not None and used is not None and var not in used and var in walk.origin and seen < 4:
        (var, _), head = walk.origin[var]
        path = head + path
        seen += 1
    try:
        name = cfunc.get_lvars()[var].name
    except Exception:  # noqa: BLE001
        name = f"v{var}"
    return f"Field({name}, {', '.join(str(i) for i in path)})" if path else name


def _set_cmt(cfunc: ida_hexrays.cfunc_t, ea: int, itp: int, text: str) -> bool:
    """Our comment through the ownership adapter (N14): a user comment at the place is kept."""
    return hx_cmts.put(cfunc, ea, itp, text, "match")


def _first_ea(ins: ida_hexrays.cinsn_t) -> int:
    """Address of the first statement of the body that has one."""
    if ins.op == ida_hexrays.cit_block:
        for s in ins.cblock:
            ea = _first_ea(s)
            if ea != BADADDR:
                return ea
        return BADADDR
    return ins.ea


def comment_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Set the summary and ``case`` comments of one function; returns how many were set."""
    from src.modules import hexrays_strconst  # S3b (it imports this module)

    w = _Walk(cfunc).run()
    strings = hexrays_strconst.string_vars(cfunc)
    by_stmt: dict[int, list[str]] = {}
    lvars = cfunc.get_lvars()
    used = _Used()
    used.apply_to(cfunc.body, None)
    for key in list(w.tb.info):
        s = w.tb.summary(key)
        if s is not None:
            first = w.tb.info[key].first
            if s.informative and first is not None and first.ea != BADADDR:
                by_stmt.setdefault(first.ea, []).append(core.format_summary(_var_name(cfunc, key, w, used.vars), s))
            continue
        fields = w.tb.record_fields(key)
        if key[0][0] in strings:  # a string: its words are compared with constants, not a record
            continue
        if not key[1] and len(fields) >= 2 and 0 <= key[0][0] < len(lvars) and lvars[key[0][0]].is_arg_var:
            ea = _first_ea(cfunc.body)
            if ea != BADADDR:
                by_stmt.setdefault(ea, []).append(core.format_record(_var_name(cfunc, key, w, used.vars), fields))
    for ea, text in hexrays_strconst.comments(cfunc):
        by_stmt.setdefault(ea, []).append(text)
    n = 0
    for ea, texts in by_stmt.items():
        n += _set_cmt(cfunc, ea, ida_hexrays.ITP_BLOCK1, "\n".join(texts))
    for ins, key, what, cases in w.switches:
        if len(cases) < 2:
            continue
        for vals in cases:
            for v in vals:
                n += _set_cmt(cfunc, ins.ea, ida_hexrays.ITP_CASE | v, w.tb.case_text(key, what, v))
    return n


def _variant_test(cfunc: ida_hexrays.cfunc_t) -> Any:
    """``var -> bool``: proven to be a variant (computed on first use, a walk is not free)."""
    cache: list[set[int]] = []

    def is_variant(var: int) -> bool:
        if not cache:
            w = _Walk(cfunc).run()
            cache.append({k[0][0] for k in w.tb.info if not k[1] and w.tb.summary(k) is not None})
        return var in cache[0]

    return is_variant


def rewrite_strings(cfunc: ida_hexrays.cfunc_t) -> int:
    """S3b: string-match constants -> ``STR8("..")`` (``src.modules.hexrays_strconst``)."""
    from src.modules import hexrays_strconst

    return hexrays_strconst.rewrite_cfunc(cfunc, _variant_test(cfunc))


def _num_expr(template: ida_hexrays.cexpr_t, value: int) -> ida_hexrays.cexpr_t:
    n = ida_hexrays.cexpr_t(template)  # a copy of an existing node (make_num inside hooks is unsafe)
    n.n._value = value
    n.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT)
    return n


Journal = list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]]


def _passes_verification(cfunc: ida_hexrays.cfunc_t) -> bool:
    try:
        cfunc.verify(ida_hexrays.ALLOW_UNUSED_LABELS, True)
    except Exception:  # noqa: BLE001  (RuntimeError = an INTERR)
        return False
    return True


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """``x == 3`` -> ``x == Val_long(1)`` on variables proven to be variants; returns the count."""
    ea = cfunc.entry_ea
    if ea in _unsafe:
        return 0
    journal: Journal = []
    count = 0
    err = ""
    try:
        w = _Walk(cfunc).run()
        for num, key, c in w.cands:
            if w.tb.summary(key) is None or num.op != ida_hexrays.cot_num:
                continue
            arg = ida_hexrays.carg_t()
            arg.assign(_num_expr(num, c))
            args = ida_hexrays.carglist_t()
            args.push_back(arg)
            call = ida_hexrays.call_helper(num.type, args, VAL_LONG)
            call.ea = num.ea
            ctree.replace(num, call)
            journal.append((num, call))
            count += 1
        if journal and not _passes_verification(cfunc):
            err = "the rewritten ctree failed verification"
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        log.error(f"match view: {err} in function 0x{ea:X}")
    if err:
        while journal:
            dst, old = journal.pop()
            ctree.replace(dst, old)
        _unsafe.add(ea)
        log.debug(f"match view: {err}; function 0x{ea:X} left without Val_long")
        return 0
    return count


class _MatchHooks(ida_hexrays.Hexrays_Hooks):
    def print_func(self, cfunc: ida_hexrays.cfunc_t, vp: Any) -> int:
        """Comments (not tree changes) and after every CMAT_FINAL pass: names are final here."""
        try:
            comment_cfunc(cfunc)
        except Exception as exc:  # noqa: BLE001 - never raise into Hex-Rays
            log.error(f"match view: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0

    def maturity(self, cfunc: ida_hexrays.cfunc_t, new_maturity: int) -> int:
        if new_maturity != ida_hexrays.CMAT_FINAL:
            return 0
        try:
            rewrite_cfunc(cfunc)
        except Exception as exc:  # noqa: BLE001
            log.error(f"match view: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        try:
            rewrite_strings(cfunc)
        except Exception as exc:  # noqa: BLE001
            log.error(f"match view (strings): {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0


# --- public API -------------------------------------------------------------------------------------------
def is_installed() -> bool:
    return _hooks is not None


def install() -> bool:
    """Hook Hex-Rays (idempotent)."""
    global _hooks
    if _hooks is not None:
        return True
    _unsafe.clear()
    from src.modules import hexrays_strconst

    hexrays_strconst.reset()
    if not ida_hexrays.init_hexrays_plugin():
        log.warn("match view: Hex-Rays is not available")
        return False
    hx_cmts.install()
    _hooks = _MatchHooks()
    if not hxorder.attach("match", _hooks):
        _hooks = None
        return False
    return True


def uninstall() -> None:
    global _hooks
    if _hooks is not None:
        hxorder.detach("match")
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
    """Action: switch the match view on/off (persisted in the IDB)."""
    if is_installed():
        uninstall()
        _store(False)
        log.info("match view: OFF")
    elif install():
        _store(True)
        log.info("match view: ON")
    from src.ida import hexrays_views

    hexrays_views.refresh_all()


def enable() -> bool:
    """Turn the view on and remember it (called by Identify All Units)."""
    if not install():
        return False
    _store(True)
    log.info("match view: on")
    return True


__all__ = ["install", "uninstall", "is_installed", "toggle", "restore", "enable", "rewrite_cfunc",
           "comment_cfunc"]
