"""String literals in compiled ``match s with "foo" -> ..`` (Phase 2 / S3b). Part of the match view.

ocamlopt turns a string match into a decision tree over the 64-bit words of the string block
(``asmcomp/strmatch.ml``, decoding in ``src.core.strconst``); Hex-Rays shows it as::

    v1 = Field(a0, 0);
    if ( v1 >= 0x30000009D949FF0LL ) { if ( v1 == 0x30000009D949FF0LL ) return 3LL; ...

Every such constant is a *word* of one of the strings. With this pass the word is shown as the text
it holds, ``STR8("...")`` (the 8-byte word; the last word also holds the padding byte, shown as
``\\x..`` only inside a character split between two words), a call so that the tree stays valid
(a ctree leaf cannot be a bare identifier, see the exception view)::

    if ( v1 >= STR8("\U0001F51D") ) ...

and comments say what the whole tree matches: a block comment before the first test,
``// match a0 (string): "go", "stop", "wait", ""``, and, for a string of several words, the whole
string on the statement that tests its last word (``// "this is a rather long string!"``): the words
of one string are collected along the path of the tree (``Field(a0, 0) == K0 && Field(a0, 1) == K1``,
also across an early ``return``).

Evidence rule (a constant compare of a field is not a string just because the bytes decode): a
word is shown as text only if (1) it is compared with ``Field(x, i)`` of a value ``x`` (a variable or
a copy of one, loads through a temporary assigned once included), (2) ``x`` is a string scrutinee:
its size is read (``Wosize_val(x)`` / ``*(x - 8) >> 10``) or at least two different constants
that decode as string words are compared with its words, (3) ``x`` is not a proven variant, and
(4) the constant decodes (``src.core.strconst.classify``: padding byte / zero gap / printable
UTF-8). Anything else stays a number. Same safety net as the ``Val_long`` rewrite: the changed ctree
is verified, a function that would not verify keeps its plain constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import ida_hexrays
import ida_idaapi
import ida_typeinf

from src.core import abi
from src.core import staticval
from src.core import strconst as core
from src.ida import ctree, log
from src.ida.reader import IdaReader
from src.modules import hexrays_match as hm

HELPER = "STR8"
WOSIZE_VAL = "Wosize_val"
_MAX_LISTED = 24  # literals shown in the block comment before "+N more"
_LINE_WIDTH = 96  # wrap the block comment

_CMP_OPS = {
    ida_hexrays.cot_eq: "eq", ida_hexrays.cot_ne: "ne",
    ida_hexrays.cot_slt: "lt", ida_hexrays.cot_ult: "lt", ida_hexrays.cot_sle: "le", ida_hexrays.cot_ule: "le",
    ida_hexrays.cot_sgt: "gt", ida_hexrays.cot_ugt: "gt", ida_hexrays.cot_sge: "ge", ida_hexrays.cot_uge: "ge",
}  # fmt: skip
_SWAP = {"lt": "gt", "gt": "lt", "le": "ge", "ge": "le", "eq": "eq", "ne": "ne"}
Known = dict[tuple[int, int], int]  # (variable, word index) -> constant the word is known to equal

_unsafe: set[int] = set()  # functions whose rewrite did not verify (kept plain)
enabled = True  # tests switch the pass off to compare with the plain text


@dataclass(slots=True)
class Event:
    """One compare of a string word with a constant."""

    num: ida_hexrays.cexpr_t | None  # None: a ``case`` label (a number Hex-Rays prints itself)
    var: int
    index: int
    value: int  # unsigned
    op: str
    ea: int  # address of the statement that holds the compare
    stmt: ida_hexrays.cinsn_t | None
    case_ea: int = ida_idaapi.BADADDR  # a case label: address of the first statement of its body
    complete: bytes | None = None  # the whole string when this compare completes the words of one


@dataclass(slots=True)
class Analysis:
    events: list[Event] = field(default_factory=list)  # accepted, in tree order
    strings: dict[int, list[bytes]] = field(default_factory=dict)  # variable -> distinct whole strings
    first: dict[int, ida_hexrays.cinsn_t] = field(default_factory=dict)  # variable -> first testing statement
    leaves: dict[int, dict[bytes, str]] = field(default_factory=dict)  # variable -> string -> what its case returns
    default: dict[int, str] = field(default_factory=dict)  # variable -> what the cases no string takes return

    @property
    def variables(self) -> set[int]:
        return {e.var for e in self.events}


class _Assigned(ida_hexrays.ctree_visitor_t):
    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.count: dict[int, int] = {}

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        if e.op in hm._ASSIGN and hm._strip(e.x).op == ida_hexrays.cot_var:
            v = hm._strip(e.x).v.idx
            self.count[v] = self.count.get(v, 0) + 1
        return 0


def _elem(e: ida_hexrays.cexpr_t) -> int:
    """Byte size of what the pointer ``e`` points to (1 for an integer: the offset is in bytes)."""
    if e.type.is_ptr():
        n = e.type.get_pointed_object().get_size()
        if 0 < n <= abi.HEADER_SIZE and abi.HEADER_SIZE % n == 0:
            return n
    return 1


def _wosize_var(e: ida_hexrays.cexpr_t) -> int | None:
    """Variable whose size ``e`` reads: ``Wosize_val(x)`` or the raw ``*(u64 *)(x - 8) >> 10``."""
    e = hm._strip(e)
    if hm._helper(e) == WOSIZE_VAL and e.a.size() == 1:
        p = hm.parse_path(e.a[0])
        return p[0][0] if p and not p[1] else None
    if e.op in (ida_hexrays.cot_ushr, ida_hexrays.cot_sshr) and hm._num(e.y) == abi.HEADER_WOSIZE_SHIFT:
        h = hm._strip(e.x)
        if h.op == ida_hexrays.cot_ptr and h.type.get_size() == abi.WORD_SIZE:
            q = hm._strip(h.x)
            if q.op == ida_hexrays.cot_sub and hm._num(q.y) == abi.HEADER_SIZE // _elem(q.x):
                p = hm.parse_path(q.x)
                return p[0][0] if p and not p[1] else None
    return None


class _Returns(ida_hexrays.ctree_visitor_t):
    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.items: list[ida_hexrays.cinsn_t] = []

    def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
        if ins.op == ida_hexrays.cit_return:
            self.items.append(ins)
        return 0


class _Sizes(ida_hexrays.ctree_visitor_t):
    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.vars: set[int] = set()

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        v = _wosize_var(e)
        if v is not None:
            self.vars.add(v)
        return 0


class _Scan:
    """One walk over the statements: word compares with the words known on the path to them."""

    def __init__(self, cfunc: ida_hexrays.cfunc_t) -> None:
        self.cfunc = cfunc
        self.raw: dict[int, Event] = {}  # num node id -> event
        self.alias_word: dict[int, tuple[int, int]] = {}  # temporary = Field(x, i), assigned once
        self.alias_var: dict[int, int] = {}  # y = x, assigned once
        self.count: dict[int, int] = {}
        self.cur: ida_hexrays.cinsn_t | None = None
        self.first: dict[int, ida_hexrays.cinsn_t] = {}
        self.cases: list[Event] = []
        self.leaves: list[tuple[int, bytes, str, int]] = []  # (variable, string, result text, return id or 0)
        self.after: ida_hexrays.cinsn_t | None = None  # the statement that runs after the current one

    # -- results of the cases (S3b: "go" -> 1) ---------------------------------------------------------
    def value_text(self, e: ida_hexrays.cexpr_t) -> str:
        """A constant OCaml int (``Val_long`` decoded), a static string / block by its text, else ``...``."""
        e = hm._strip(e)
        if e.op == ida_hexrays.cot_num:
            n = int(e.numval()) & core.WORD_MASK
            if n & 1:
                if n >> 63:
                    n -= 1 << 64
                return str((n - 1) >> 1)
        elif e.op == ida_hexrays.cot_obj:
            try:
                text = staticval.render_static(IdaReader(), e.obj_ea)
            except Exception:  # noqa: BLE001
                text = None
            if text:
                return text
        return "..."

    def leaf(self, ins: ida_hexrays.cinsn_t | None) -> tuple[str, int] | None:
        """``(result text, id of the return statement)`` of the code a matched string runs: a ``return`` (alone
        in its block) with a simple value gives its text, any other code ``...``; None: no code known."""
        while ins is not None and ins.op == ida_hexrays.cit_block:
            inner = [x for x in ins.cblock if x.op != ida_hexrays.cit_empty]
            if not inner:
                return None
            ins = inner[0]
        if ins is None:
            return None
        if ins.op == ida_hexrays.cit_return:
            return self.value_text(ins.creturn.expr), ins.obj_id
        return "...", 0

    def note_leaves(self, known: Known, extra: Known, ins: ida_hexrays.cinsn_t | None) -> None:
        """The words ``extra`` (equal on the path to ``ins``) complete a string: ``ins`` is what it runs."""
        found = self.leaf(ins)
        if found is None:
            return
        for ref in extra:
            if ref in known:
                continue
            whole = _complete({**known, **extra}, ref)
            if whole is not None:
                self.leaves.append((ref[0], whole, found[0], found[1]))

    # -- words ---------------------------------------------------------------------------------------
    def root(self, v: int) -> int:
        seen = 0
        while v in self.alias_var and seen < 16:
            v, seen = self.alias_var[v], seen + 1
        return v

    def word_ref(self, e: ida_hexrays.cexpr_t) -> tuple[int, int] | None:
        """``(variable, word index)`` when ``e`` loads word ``i`` of the block variable points to."""
        e = hm._strip(e)
        if e.op == ida_hexrays.cot_asg and hm._strip(e.x).op == ida_hexrays.cot_var:
            ref = self.word_ref(e.y)
            if ref is not None and self.count.get(hm._strip(e.x).v.idx) == 1:
                self.alias_word[hm._strip(e.x).v.idx] = ref
            return ref
        if e.op == ida_hexrays.cot_var:
            return self.alias_word.get(e.v.idx)
        p = hm.parse_path(e)
        if p is None or len(p[1]) != 1:
            return None
        return self.root(p[0][0]), p[1][0]

    def note_assign(self, e: ida_hexrays.cexpr_t) -> None:
        """``v = Field(x, i)`` / ``v = x`` with ``v`` assigned once: ``v`` stands for it."""
        lhs, rhs = hm._strip(e.x), hm._strip(e.y)
        if lhs.op != ida_hexrays.cot_var or self.count.get(lhs.v.idx) != 1:
            return
        if rhs.op == ida_hexrays.cot_var and rhs.v.idx != lhs.v.idx:
            self.alias_var[lhs.v.idx] = self.root(rhs.v.idx)
            return
        ref = self.word_ref(rhs)
        if ref is not None:
            self.alias_word[lhs.v.idx] = ref

    # -- conditions ----------------------------------------------------------------------------------
    def compare(self, e: ida_hexrays.cexpr_t, known: Known) -> tuple[Known, Known]:
        lhs, rhs = hm._strip(e.x), hm._strip(e.y)
        op = _CMP_OPS[e.op]
        if lhs.op == ida_hexrays.cot_num and rhs.op != ida_hexrays.cot_num:
            lhs, rhs, op = rhs, lhs, _SWAP[op]
        if rhs.op != ida_hexrays.cot_num:
            return {}, {}
        ref = self.word_ref(lhs)
        if ref is None:
            return {}, {}
        value = int(rhs.numval()) & core.WORD_MASK
        if core.classify(value, ref[1]) is None:
            return {}, {}
        self.event(rhs, ref, value, op, known)
        if op == "eq":
            return {ref: value}, {}
        if op == "ne":
            return {}, {ref: value}
        return {}, {}

    def event(self, num: ida_hexrays.cexpr_t, ref: tuple[int, int], value: int, op: str, known: Known) -> None:
        if num.obj_id in self.raw:
            return
        stmt = self.cur
        ev = Event(num, ref[0], ref[1], value, op, stmt.ea if stmt is not None else ida_idaapi.BADADDR, stmt)
        if op in ("eq", "ne"):
            ev.complete = _complete({**known, ref: value}, ref)
        self.raw[num.obj_id] = ev
        if stmt is not None:
            self.first.setdefault(ref[0], stmt)

    def cond(self, e: ida_hexrays.cexpr_t, known: Known) -> tuple[Known, Known]:
        """Scan a condition; returns the words known to be equal when it is true / false."""
        e = hm._strip(e)
        op = e.op
        if op == ida_hexrays.cot_lnot:
            t, f = self.cond(e.x, known)
            return f, t
        if op == ida_hexrays.cot_land:
            tx, _ = self.cond(e.x, known)
            ty, _ = self.cond(e.y, {**known, **tx})
            return {**tx, **ty}, {}
        if op == ida_hexrays.cot_lor:
            _, fx = self.cond(e.x, known)
            _, fy = self.cond(e.y, {**known, **fx})
            return {}, {**fx, **fy}
        if op in _CMP_OPS:
            return self.compare(e, known)
        self.expr(e, known)
        return {}, {}

    def expr(self, e: ida_hexrays.cexpr_t, known: Known) -> None:
        if e.op == ida_hexrays.cot_empty:
            return
        scan = self

        class V(ida_hexrays.ctree_visitor_t):
            def __init__(self) -> None:
                super().__init__(ida_hexrays.CV_FAST)

            def visit_expr(self, x: ida_hexrays.cexpr_t) -> int:
                if x.op == ida_hexrays.cot_asg:
                    scan.note_assign(x)
                elif x.op in _CMP_OPS:
                    scan.compare(x, known)
                return 0

        V().apply_to_exprs(e, None)

    # -- statements ----------------------------------------------------------------------------------
    def own_expr(self, ins: ida_hexrays.cinsn_t) -> ida_hexrays.cexpr_t | None:
        """The expression a statement evaluates itself (not those of the statements below it)."""
        op = ins.op
        if op == ida_hexrays.cit_expr:
            return ins.cexpr
        if op == ida_hexrays.cit_if:
            return ins.cif.expr
        if op == ida_hexrays.cit_switch:
            return ins.cswitch.expr
        if op == ida_hexrays.cit_return:
            return ins.creturn.expr
        return None

    def note_size(self, ins: ida_hexrays.cinsn_t) -> None:
        """The first statement that reads the size of a string is where the summary goes."""
        e = self.own_expr(ins)
        if e is None or e.op == ida_hexrays.cot_empty:
            return
        s = _Sizes()
        s.apply_to_exprs(e, None)
        for v in s.vars:
            self.first.setdefault(self.root(v), ins)

    def stmt(self, ins: ida_hexrays.cinsn_t, known: Known) -> Known:
        op = ins.op
        outer, self.cur = self.cur, ins
        self.note_size(ins)
        try:
            if op == ida_hexrays.cit_block:
                self.cur = outer
                items = list(ins.cblock)
                after = self.after
                try:
                    for i, s in enumerate(items):
                        self.after = items[i + 1] if i + 1 < len(items) else after
                        known = self.stmt(s, known)
                finally:
                    self.after = after
                return known
            if op == ida_hexrays.cit_expr:
                self.expr(ins.cexpr, known)
            elif op == ida_hexrays.cit_return:
                self.expr(ins.creturn.expr, known)
            elif op == ida_hexrays.cit_if:
                return self.if_(ins, known)
            elif op == ida_hexrays.cit_switch:
                self.switch(ins, known)
            elif op in (ida_hexrays.cit_for, ida_hexrays.cit_while, ida_hexrays.cit_do):
                self.loop(ins, known)
            return known
        finally:
            self.cur = outer

    def switch(self, ins: ida_hexrays.cinsn_t, known: Known) -> None:
        sw = ins.cswitch
        self.expr(sw.expr, known)
        ref = self.word_ref(sw.expr)
        for c in sw.cases:
            inner = dict(known)
            vals = [int(v) & core.WORD_MASK for v in c.values]
            if ref is not None and len(vals) == 1 and core.classify(vals[0], ref[1]) is not None:
                ev = Event(None, ref[0], ref[1], vals[0], "eq", ins.ea, ins, hm._first_ea(c))
                ev.complete = _complete({**known, ref: vals[0]}, ref)
                self.cases.append(ev)
                self.note_leaves(known, {ref: vals[0]}, c)
                self.first.setdefault(ref[0], ins)
                inner[ref] = vals[0]
            self.stmt(c, inner)

    def if_(self, ins: ida_hexrays.cinsn_t, known: Known) -> Known:
        c = ins.cif
        t, f = self.cond(c.expr, known)
        self.note_leaves(known, t, c.ithen)  # the condition is true: those words are the string
        self.note_leaves(known, f, c.ielse if c.ielse is not None else self.after)  # false: ditto
        self.stmt(c.ithen, {**known, **t})
        has_else = c.ielse is not None
        if has_else:
            self.stmt(c.ielse, {**known, **f})
        then_ends = hm._terminates(c.ithen)
        else_ends = has_else and hm._terminates(c.ielse)
        if then_ends and not else_ends:
            return {**known, **f}
        if else_ends and not then_ends:
            return {**known, **t}
        return known

    def loop(self, ins: ida_hexrays.cinsn_t, known: Known) -> None:
        after, self.after = self.after, None
        try:
            self._loop(ins, known)
        finally:
            self.after = after

    def _loop(self, ins: ida_hexrays.cinsn_t, known: Known) -> None:
        if ins.op == ida_hexrays.cit_for:
            c = ins.cfor
            self.expr(c.init, known)
            self.expr(c.expr, known)
            self.expr(c.step, known)
            self.stmt(c.body, dict(known))
        elif ins.op == ida_hexrays.cit_while:
            self.expr(ins.cwhile.expr, known)
            self.stmt(ins.cwhile.body, dict(known))
        else:
            self.stmt(ins.cdo.body, dict(known))
            self.expr(ins.cdo.expr, known)


def _complete(known: Known, ref: tuple[int, int]) -> bytes | None:
    """The whole string the words ``known`` (the last one is ``ref``) spell, None when they are not one."""
    var = ref[0]
    mine = {i: v for (x, i), v in known.items() if x == var}
    last = [i for i, v in mine.items() if (w := core.classify(v, i)) is not None and w.kind == "last"]
    if not last:
        return None
    k = max(last)
    if k < ref[1] or any(i not in mine for i in range(k + 1)):
        return None
    return core.assemble([mine[i] for i in range(k + 1)])


def analyze(cfunc: ida_hexrays.cfunc_t, is_variant: Callable[[int], bool] | None = None) -> Analysis:
    """Find the string-word compares of the function that pass the evidence rule."""
    scan = _Scan(cfunc)
    a = _Assigned()
    a.apply_to(cfunc.body, None)
    scan.count = a.count
    s = _Sizes()
    s.apply_to(cfunc.body, None)
    scan.stmt(cfunc.body, {})
    out = Analysis()
    if not scan.raw and not scan.cases:
        return out
    sized = {scan.root(v) for v in s.vars}
    by_var: dict[int, list[Event]] = {}
    for ev in [*scan.raw.values(), *scan.cases]:
        by_var.setdefault(scan.root(ev.var), []).append(ev)
    for var, evs in by_var.items():
        distinct = len({e.value for e in evs})
        if var not in sized and distinct < 2:
            continue
        if is_variant is not None and is_variant(var):
            continue
        out.events += evs
        seen: list[bytes] = []
        for e in evs:
            e.var = var
            if e.complete is not None and e.complete not in seen:  # (eq / ne / case labels)
                seen.append(e.complete)
        out.strings[var] = sorted(seen)
        if var in scan.first:
            out.first[var] = scan.first[var]
    _results(cfunc, scan, out)
    return out


def _results(cfunc: ida_hexrays.cfunc_t, scan: _Scan, out: Analysis) -> None:
    """What each string's case returns, and what the others return (when the function has one string match)."""
    taken: set[int] = set()
    for var, whole, text, ret in scan.leaves:
        var = scan.root(var)
        if var in out.strings and whole in out.strings[var]:
            out.leaves.setdefault(var, {}).setdefault(whole, text)
            if ret:
                taken.add(ret)
    if len(out.strings) != 1:
        return
    r = _Returns()
    r.apply_to(cfunc.body, None)
    others = {scan.value_text(x.creturn.expr) if x.creturn.expr.op != ida_hexrays.cot_empty else "..."
              for x in r.items if x.obj_id not in taken}
    if len(others) == 1 and "..." not in others:
        out.default[next(iter(out.strings))] = others.pop()


# --- display -----------------------------------------------------------------------------------------------
def _word(ev: Event) -> core.Word:
    info = core.classify(ev.value, ev.index)
    assert info is not None
    return info


def word_text(ev: Event) -> str:
    return core.fragment_text(_word(ev).data)


@dataclass(slots=True)
class Notes:
    """What the comments need, kept as plain data: the ctree no longer holds the numbers at print time."""

    strings: dict[int, list[bytes]]  # variable -> distinct whole strings
    first: dict[int, int]  # variable -> address of the first statement that tests it
    complete: list[tuple[int, bytes]]  # (address of the statement, whole string) for strings of several words
    cases: list[tuple[int, str]]  # (address of the first statement of a case body, text) for switch labels
    leaves: dict[int, dict[bytes, str]] = field(default_factory=dict)  # variable -> string -> result of its case
    default: dict[int, str] = field(default_factory=dict)  # variable -> result of the other cases


_notes: dict[int, Notes] = {}  # function entry -> notes of the last CMAT_FINAL


def string_vars(cfunc: ida_hexrays.cfunc_t) -> set[int]:
    """Variables the last analysis of ``cfunc`` found to be string scrutinees."""
    n = _notes.get(cfunc.entry_ea)
    return set(n.strings) if n else set()


def comments(cfunc: ida_hexrays.cfunc_t) -> list[tuple[int, str]]:
    """``(address, text)`` block comments (``ITP_BLOCK1``): the summary before the first test of each
    string, the case label texts and the whole string before the compare that completes it. The
    match view puts them with its own, so that two comments for one statement are joined."""
    notes = _notes.get(cfunc.entry_ea)
    if notes is None:
        return []
    out: list[tuple[int, str]] = []
    lvars = cfunc.get_lvars()
    for var, strings in notes.strings.items():
        ea = notes.first.get(var, hm.BADADDR)
        if ea == hm.BADADDR:
            continue
        try:
            name = lvars[var].name
        except Exception:  # noqa: BLE001
            name = f"v{var}"
        out.append((ea, _summary(name, strings, notes.leaves.get(var), notes.default.get(var))))
    out += notes.cases
    single = {(ea, strings[0]) for var, strings in notes.strings.items()
              if len(strings) == 1 and (ea := notes.first.get(var, hm.BADADDR)) != hm.BADADDR}  # said by the summary
    out += [(ea, "string " + core.literal(text)) for ea, text in notes.complete if (ea, text) not in single]
    return out


def _summary(name: str, strings: list[bytes], leaves: dict[bytes, str] | None = None,
             default: str | None = None) -> str:
    head = f"match {name} (string"
    if not strings:
        return head + "): words compared with constants"
    head += f", {len(strings)} case{'s' if len(strings) != 1 else ''}): "
    lits = core.case_pieces(strings, leaves, default, _MAX_LISTED)
    lines: list[str] = []
    cur = head
    for i, lit in enumerate(lits):
        piece = lit + ("," if i + 1 < len(lits) else "")
        if len(cur) + len(piece) > _LINE_WIDTH and cur.strip() != head.strip():
            lines.append(cur.rstrip())
            cur = "   "
        cur += piece + " "
    lines.append(cur.rstrip())
    return "\n".join(lines)


def _str_expr(template: ida_hexrays.cexpr_t, text: str) -> ida_hexrays.cexpr_t:
    lit = ida_hexrays.cexpr_t()
    lit.op = ida_hexrays.cot_str
    lit.string = text
    tif = ida_typeinf.tinfo_t()
    ida_typeinf.parse_decl(tif, None, "char *;", ida_typeinf.PT_SIL)
    lit.type = tif
    args = ida_hexrays.carglist_t()
    arg = ida_hexrays.carg_t()
    arg.assign(lit)
    args.push_back(arg)
    call = ida_hexrays.call_helper(template.type, args, HELPER)
    call.ea = template.ea
    return call


def _passes_verification(cfunc: ida_hexrays.cfunc_t) -> bool:
    try:
        cfunc.verify(ida_hexrays.ALLOW_UNUSED_LABELS, True)
    except Exception:  # noqa: BLE001
        return False
    return True


def _make_notes(an: Analysis) -> Notes | None:
    if not an.events:
        return None
    seen: set[tuple[int, bytes]] = set()
    complete: list[tuple[int, bytes]] = []
    cases: list[tuple[int, str]] = []
    for ev in an.events:
        if ev.num is None:
            if ev.case_ea != hm.BADADDR:
                cases.append((ev.case_ea, "string " + core.literal(ev.complete) if ev.complete is not None
                              else f'{HELPER}({core.fragment(_word(ev).data)})'))
            continue
        if ev.complete is not None and ev.index > 0 and ev.ea != hm.BADADDR and (ev.ea, ev.complete) not in seen:
            seen.add((ev.ea, ev.complete))
            complete.append((ev.ea, ev.complete))
    return Notes(an.strings, {v: s.ea for v, s in an.first.items()}, complete, cases, an.leaves, an.default)


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t, is_variant: Callable[[int], bool] | None = None) -> int:
    """``v1 == 0x300000074696177`` -> ``v1 == STR8("wait")`` for string words; returns the count.

    Also records what the comments need (:func:`comments` runs later, at print time)."""
    ea = cfunc.entry_ea
    _notes.pop(ea, None)
    if not enabled:
        return 0
    journal: list[tuple[ida_hexrays.cexpr_t, ida_hexrays.cexpr_t]] = []
    err = ""
    try:
        an = analyze(cfunc, is_variant)
        notes = _make_notes(an)
        if notes is not None:
            _notes[ea] = notes
        if ea in _unsafe:
            return 0
        for ev in an.events:
            if ev.num is None or ev.num.op != ida_hexrays.cot_num:
                continue
            call = _str_expr(ev.num, word_text(ev))
            ctree.replace(ev.num, call)
            journal.append((ev.num, call))
        if journal and not _passes_verification(cfunc):
            err = "the rewritten ctree failed verification"
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        log.error(f"match view (strings): {err} in function 0x{ea:X}")
    if err:
        while journal:
            dst, old = journal.pop()
            ctree.replace(dst, old)
        _unsafe.add(ea)
        log.debug(f"match view (strings): {err}; function 0x{ea:X} left without STR8")
        return 0
    return len(journal)


def reset() -> None:
    _unsafe.clear()
    _notes.clear()


__all__: list[Any] = ["analyze", "comments", "rewrite_cfunc", "string_vars", "reset", "HELPER"]
