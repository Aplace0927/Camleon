"""Block tags and closure info as names in Hex-Rays pseudocode (Phase 2 / S8).

The runtime tags (``Closure_tag`` 247 ... ``Custom_tag`` 255, ``mlvalues.h``) are an IDA enum,
``ocaml_tag`` (:class:`OCamlTagEnum`, registered through ``config/types.toml``; values from
``src/core/abi.py``, identical in OCaml 5.0 .. 5.5). The pass below writes them where the context
*proves* that a constant is a tag, at ``hxe_maturity == CMAT_FINAL`` (*ctree*, displayed text only,
nothing is persisted per function)::

    CAML_ALLOC(1LL, 253LL)                    ->  CAML_ALLOC(1LL, Double_tag)
    caml_alloc(2, 254)  / caml_alloc_small    ->  caml_alloc(2, Double_array_tag)
    Tag_val(x) == 252  /  Tag_val(x) < 251    ->  Tag_val(x) == String_tag / < No_scan_tag
    (unsigned __int8)Hd_val(x) == 254LL       ->  ... == Double_array_tag
    *(unsigned __int8 *)(x - 8) == 247        ->  ... == Closure_tag       (raw header byte)
    v1 = CAML_ALLOC(3, 247); v1[1] = 0x100000000000005LL;
                                              ->  v1[1] = CLOSINFO(1, 2);   (arity, startenv)
    young_ptr_1[0] = 3072LL (inline allocation, clean view off)  ->  Make_header(3, 0)

*How the names are printed.* A ``cot_num`` of Hex-Rays prints an enum member only when its
``number_format_t`` is an enum format **and** the node's type is that enum: ``type = ocaml_tag``,
``nf.flags = FF_0ENUM``, ``nf.type_name = "ocaml_tag"``, ``nf.props = NF_FIXED | NF_VALID``
(setting only one of them stops the decompilation with ``INTERR 50672 / 52378 / 52381``). The
printed value is chosen by ``nf.serial`` among the members that share a value (251 is both
``Abstract_tag`` and ``No_scan_tag``: the second one in range tests). Nodes that are not numbers
(header words, closure info) are replaced by a helper call (``Make_header``, ``CLOSINFO``).

What counts as proof (anything else is left alone, so ``Tag_val(x) == 3`` stays ``3``):

* the ``tag`` argument of the ``CAML_ALLOC`` helper of the clean view and of the runtime
  allocators of ``abi.TAG_ALLOCATORS`` (``caml_alloc``, ``caml_alloc_small``, ``caml_alloc_shr``,
  ``caml_alloc_N(tag, ...)``, ``caml_atom``);
* a comparison between a *tag expression* and a constant 244 .. 255. A tag expression is
  ``Tag_val(x)``, the byte at ``x - 8``, the low byte (cast, ``LOBYTE``, ``& 0xFF``) of ``Hd_val(x)``
  or of the word at ``x - 8``, or a local variable of which every assignment is one of these. It
  works the same with the int view (``Tag_val``) on or off (raw header loads), whichever pass runs
  first.
* the closure info word stored in word 1 of a block that was allocated with tag 247 (the same
  allocation helpers, or an inline allocation whose header word says so) and decodes as
  ``src.core.tags.as_closinfo``. Blocks of partial applications (``caml_curryN_K`` code word) are
  left to the closure view, which reads that word as a number.

``switch (Tag_val(x))`` case labels are not touched (Hex-Rays prints them from ``ccase_t``).
Anything that does not match is left unchanged, and every exception is logged and swallowed:
decompilation must never fail because of this pass.

Toggle ``Edit/Camleon/Toggle tag names view`` (persisted under ``"tags_view"``, default ON through
Identify All Units); API ``install() / uninstall() / is_installed() / toggle() / restore() /
enable()``. The result is pseudocode, not compilable C.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ida_hexrays
import ida_bytes
import ida_idp
import ida_loader
import ida_name
import ida_nalt
import ida_typeinf

from src.core import abi, header, tags
from src.core import patterns as pat
from src.core.closure_calls import HelperKind, parse_helper
from src.ida import hxorder
from src.ida import ctree, log, types
from src.modules import hexrays_payload, hexrays_stdlib, hexrays_values, program

STORE_KEY = "tags_view"
ALLOC_HELPER = "CAML_ALLOC"  # pseudo-call produced by the clean-decompilation pass (hexrays_gc)
TAG_VAL, HD_VAL = "Tag_val", "Hd_val"  # helpers of the int view (hexrays_untag)
CLOSINFO_HELPER, MAKE_HEADER_HELPER = "CLOSINFO", "Make_header"
CLOSURE_TAG = abi.Tag.CLOSURE.value
_NF_FIXED, _NF_VALID = 0x01, 0x20  # hexrays.hpp number_format_t props
_TAG, _HDR = "tag", "hdr"  # kinds of an expression (see _Facts)

_hooks: _TagHooks | None = None
_db: tuple[tuple[str, str], tuple[int, int, int]] | None = None


class OCamlTagEnum:
    """``enum ocaml_tag { Forcing_tag = 244, ..., Custom_tag = 255 }`` (config/types.toml)."""

    @classmethod
    def plugin_initialize(cls) -> bool:
        return types.ensure_enum(abi.TAG_ENUM_NAME, tags.tag_members(_version_or_none()))


# --- version / enum --------------------------------------------------------------------------------
def _version_or_none() -> tuple[int, int, int] | None:
    """OCaml version of the IDB (cached per database: detection scans every name)."""
    global _db
    try:
        key = (ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "", ida_nalt.retrieve_input_file_md5().hex())
        if _db is None or _db[0] != key:
            from src.modules import symbol  # local: keeps the module importable without symbol

            _db = (key, symbol.detect_idb_profile().version)
        return _db[1]
    except Exception:  # noqa: BLE001 - the tag table does not depend on it today
        return None


def _enum() -> ida_typeinf.tinfo_t | None:
    """The ``ocaml_tag`` type (looked up every time: a tinfo kept across databases raises when freed)."""
    tif = types.get_named_tinfo(abi.TAG_ENUM_NAME)
    if tif is None or not tif.is_enum():
        if not OCamlTagEnum.plugin_initialize():
            return None
        tif = types.get_named_tinfo(abi.TAG_ENUM_NAME)
    return tif


# --- ctree helpers -----------------------------------------------------------------------------------
def _strip(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    while e.op == ida_hexrays.cot_cast:
        e = e.x
    return e


def _callee(e: ida_hexrays.cexpr_t) -> str:
    """Name of a call's callee: the helper name (``Tag_val``) or the symbol (``caml_alloc``)."""
    f = _strip(e.x)
    if f.op == ida_hexrays.cot_helper:
        return f.helper
    if f.op == ida_hexrays.cot_obj:
        return pat.norm_name(ida_name.get_name(f.obj_ea) or "")
    return ""


def _num(e: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t | None:
    """The ``cot_num`` under any casts, else None."""
    s = _strip(e)
    return s if s.op == ida_hexrays.cot_num else None


def _make_call(ret: ida_typeinf.tinfo_t, name: str, args: list[ida_hexrays.cexpr_t], ea: int) -> ida_hexrays.cexpr_t:
    cargs = ida_hexrays.carglist_t()
    for a in args:
        carg = ida_hexrays.carg_t()
        carg.assign(a)
        cargs.push_back(carg)
    call = ida_hexrays.call_helper(ret, cargs, name)
    call.ea = ea
    return call


def _int_num(value: int, template: ida_hexrays.cexpr_t) -> ida_hexrays.cexpr_t:
    """A plain ``int`` number node with the position of ``template`` (a copy: ``make_num`` objects
    are registered with Hex-Rays and misbehave when created inside a hook). A negative value is
    ``-n`` (a ``cot_neg``: a 4-byte number would print as ``0xFFFFFFFE``)."""
    num = ida_hexrays.cexpr_t(template)
    num.n._value = abs(value) & abi.WORD_MASK
    num.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT)
    if value >= 0:
        return num
    neg = ida_hexrays.cexpr_t(ida_hexrays.cot_neg, num)
    neg.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT)
    neg.ea = template.ea
    return neg


def is_enum_num(num: ida_hexrays.cexpr_t) -> bool:
    return num.n.nf.type_name == abi.TAG_ENUM_NAME and num.type.is_enum()


def set_tag_enum(num: ida_hexrays.cexpr_t, serial: int = 0) -> bool:
    """Make the number node ``num`` print as its ``ocaml_tag`` member (False: left unchanged)."""
    tif = _enum()
    if tif is None or num.op != ida_hexrays.cot_num or is_enum_num(num):
        return False
    nf = num.n.nf
    nf.flags = ida_bytes.FF_0ENUM
    nf.opnum = chr(0)
    nf.type_name = abi.TAG_ENUM_NAME
    nf.serial = serial
    nf.props = chr(_NF_FIXED | _NF_VALID)
    num.type = tif
    return True


# --- facts about a function (kinds of expressions) -----------------------------------------------------
_ASSIGN_OPS = frozenset(range(ida_hexrays.cot_asgbor, ida_hexrays.cot_asgumod + 1))
_MUTATING = frozenset({ida_hexrays.cot_postinc, ida_hexrays.cot_postdec, ida_hexrays.cot_preinc,
                       ida_hexrays.cot_predec})  # fmt: skip
_RELATIONAL = {ida_hexrays.cot_slt: True, ida_hexrays.cot_sle: True, ida_hexrays.cot_sgt: True,
               ida_hexrays.cot_sge: True, ida_hexrays.cot_ult: True, ida_hexrays.cot_ule: True,
               ida_hexrays.cot_ugt: True, ida_hexrays.cot_uge: True,
               ida_hexrays.cot_eq: False, ida_hexrays.cot_ne: False}  # fmt: skip


# statements after which what a block knows about its variables no longer holds (return/goto end it)
_BARRIERS = frozenset({ida_hexrays.cit_for, ida_hexrays.cit_while, ida_hexrays.cit_do, ida_hexrays.cit_switch})


class _Defs(ida_hexrays.ctree_visitor_t):
    """Every assignment to every local; locals that are modified in other ways or whose address is taken."""

    def __init__(self) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.defs: dict[int, list[ida_hexrays.cexpr_t]] = {}
        self.bad: set[int] = set()

    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        op = e.op
        if op == ida_hexrays.cot_asg:
            x = _strip(e.x)
            if x.op == ida_hexrays.cot_var:
                self.defs.setdefault(x.v.idx, []).append(e.y)
        elif op in _ASSIGN_OPS or op in _MUTATING:
            x = _strip(e.x)
            if x.op == ida_hexrays.cot_var:
                self.bad.add(x.v.idx)
        elif op == ida_hexrays.cot_ref:
            x = _strip(e.x)
            if x.op == ida_hexrays.cot_var:
                self.bad.add(x.v.idx)
        return 0


def _alloc_ptr_mreg() -> int:
    """Microcode register number of ``r15`` (the minor-heap allocation pointer)."""
    return ida_hexrays.reg2mreg(ida_idp.str2reg(abi.ALLOC_PTR_REG))


class _Facts:
    """Classifies expressions of one function as a tag byte (``_TAG``) or a header word (``_HDR``)."""

    def __init__(self, cfunc: ida_hexrays.cfunc_t) -> None:
        self.cfunc = cfunc
        d = _Defs()
        d.apply_to(cfunc.body, None)
        self.defs, self.bad = d.defs, d.bad
        self._memo: dict[int, str | None] = {}

    # an address ``x - 8``: the header of the block ``x`` ------------------------------------------
    @staticmethod
    def _scaled(base: ida_hexrays.cexpr_t, k: int) -> int:
        t = base.type
        return k * (t.get_pointed_object().get_size() if t.is_ptr() else 1)

    def _is_header_addr(self, a: ida_hexrays.cexpr_t) -> bool:
        a = _strip(a)
        if a.op in (ida_hexrays.cot_sub, ida_hexrays.cot_add):
            y = _strip(a.y)
            if y.op != ida_hexrays.cot_num:
                return False
            k = int(y.numval())
            if a.op == ida_hexrays.cot_sub:
                k = -k
            elif k >> 63:
                k -= 1 << 64
            elif k >> 31 and y.type.get_size() <= 4:
                k -= 1 << 32
            return self._scaled(_strip(a.x), k) == -abi.HEADER_SIZE
        return False

    def _word_kind(self, size: int) -> str | None:
        return _TAG if size == 1 else _HDR if size == abi.WORD_SIZE else None

    # --------------------------------------------------------------------------------------------
    def kind(self, e: ida_hexrays.cexpr_t, depth: int = 0) -> str | None:
        if depth > 8:
            return None
        op = e.op
        if op == ida_hexrays.cot_cast:
            inner = self.kind(e.x, depth + 1)
            size = e.type.get_size()
            if inner is None:
                return None
            if size == 1 or inner == _TAG:
                return _TAG
            return _HDR if size == abi.WORD_SIZE else None
        if op == ida_hexrays.cot_call:
            name = _callee(e)
            if name == TAG_VAL:
                return _TAG
            if name == HD_VAL:
                return _HDR
            if name in ("LOBYTE", "BYTE") and e.a.size() == 1 and self.kind(e.a[0], depth + 1) is not None:
                return _TAG
            if name == "Long_val" and e.a.size() == 1:  # Obj.tag x: Long_val(caml_obj_tag(x)) (S9)
                inner = _strip(e.a[0])
                if inner.op == ida_hexrays.cot_call and _callee(inner) == "caml_obj_tag":
                    return _TAG
            return None
        if op == ida_hexrays.cot_ptr:
            return self._word_kind(e.type.get_size()) if self._is_header_addr(e.x) else None
        if op == ida_hexrays.cot_idx:  # p[-1] with p a word pointer, p[-8] with a byte pointer
            k = _strip(e.y)
            if k.op == ida_hexrays.cot_num:
                v = int(k.numval())
                v -= (1 << 64) if v >> 63 else 0
                if self._scaled(_strip(e.x), v) == -abi.HEADER_SIZE:
                    return self._word_kind(e.type.get_size())
            return None
        if op == ida_hexrays.cot_band:
            for a, m in ((e.x, e.y), (e.y, e.x)):
                n = _num(m)
                if n is not None and int(n.numval()) == 0xFF and self.kind(a, depth + 1) is not None:
                    return _TAG
            return None
        if op == ida_hexrays.cot_var:
            return self._var_kind(e.v.idx, depth)
        return None

    def _var_kind(self, idx: int, depth: int) -> str | None:
        if idx in self._memo:
            return self._memo[idx]
        self._memo[idx] = None  # cycles: unproven
        lv = self.cfunc.get_lvars()[idx]
        res = None
        if not lv.is_arg_var and idx not in self.bad and self.defs.get(idx):
            kinds = {self.kind(rhs, depth + 1) for rhs in self.defs[idx]}
            if len(kinds) == 1:
                res = next(iter(kinds))
        self._memo[idx] = res
        return res

    def is_young(self, e: ida_hexrays.cexpr_t) -> bool:
        """A local that holds the allocation pointer (r15) of an inline allocation."""
        s = _strip(e)
        if s.op != ida_hexrays.cot_var:
            return False
        lv = self.cfunc.get_lvars()[s.v.idx]
        loc = lv.location
        return lv.is_reg_var() and loc.is_reg1() and loc.reg1() == _alloc_ptr_mreg()


# --- the rewriting visitor -----------------------------------------------------------------------------
def _word_ref(lhs: ida_hexrays.cexpr_t) -> tuple[int, int] | None:
    """``(var, word index)`` of ``v[k]`` / ``*v`` / ``*(v + k)`` (k scaled by the pointee size)."""
    if lhs.op == ida_hexrays.cot_idx:
        b, k = _strip(lhs.x), _strip(lhs.y)
        if b.op == ida_hexrays.cot_var and k.op == ida_hexrays.cot_num:
            return _word_of(b, int(k.numval()))
        if b.op == ida_hexrays.cot_call and _callee(b) == "Op_val" and b.a.size() == 1 and k.op == ida_hexrays.cot_num:
            v = _strip(b.a[0])  # the field view's spelling of a store: Op_val(v)[k] (S9)
            if v.op == ida_hexrays.cot_var:
                return v.v.idx, int(k.numval())
        return None
    if lhs.op == ida_hexrays.cot_ptr:
        a = _strip(lhs.x)
        if a.op == ida_hexrays.cot_var:
            return a.v.idx, 0
        if a.op == ida_hexrays.cot_add:
            b, k = _strip(a.x), _strip(a.y)
            if b.op == ida_hexrays.cot_var and k.op == ida_hexrays.cot_num:
                return _word_of(b, int(k.numval()))
    return None


def _word_of(base: ida_hexrays.cexpr_t, k: int) -> tuple[int, int] | None:
    t = base.type
    size = t.get_pointed_object().get_size() if t.is_ptr() else 0
    if size <= 0 or k >> 31:
        return None
    off = k * size
    return (base.v.idx, off // abi.WORD_SIZE) if off % abi.WORD_SIZE == 0 else None


class _Rewriter(ida_hexrays.ctree_visitor_t):
    def __init__(self, cfunc: ida_hexrays.cfunc_t, structural: bool = True) -> None:
        super().__init__(ida_hexrays.CV_FAST)
        self.cfunc = cfunc
        self.structural = structural  # False: only give names to numbers (no node is replaced)
        self.facts = _Facts(cfunc)
        self.named = 0  # tag constants given a name
        self.closinfo = 0
        self.headers = 0

    # expressions: allocation tags, tag comparisons ------------------------------------------------
    def visit_expr(self, e: ida_hexrays.cexpr_t) -> int:
        try:
            if e.op == ida_hexrays.cot_call:
                self._call(e)
            elif e.op in _RELATIONAL:
                self._compare(e)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"tag view: {type(exc).__name__}: {exc} (expression left unchanged)")
        return 0

    def _name(self, num: ida_hexrays.cexpr_t, relational: bool = False) -> None:
        value = int(num.numval())
        if tags.is_special_tag(value) and set_tag_enum(num, tags.enum_serial(value, relational)):
            self.named += 1

    def _call(self, e: ida_hexrays.cexpr_t) -> None:
        name = _callee(e)
        idx = 1 if name == ALLOC_HELPER else tags.allocator_tag_arg(name)
        if idx is None or e.a.size() <= idx:
            return
        n = _num(e.a[idx])
        if n is not None:
            self._name(n)

    def _compare(self, e: ida_hexrays.cexpr_t) -> None:
        for tag_side, const in ((e.x, e.y), (e.y, e.x)):
            n = _num(const)
            if n is None or not tags.is_special_tag(int(n.numval())):
                continue
            if self.facts.kind(tag_side) == _TAG:
                self._name(n, _RELATIONAL[e.op])
            return

    # statements: closure info and inline allocation headers ----------------------------------------
    def visit_insn(self, ins: ida_hexrays.cinsn_t) -> int:
        if self.structural and ins.op == ida_hexrays.cit_block:
            try:
                self._block(ins.cblock)
            except Exception as exc:  # never raise into Hex-Rays
                log.error(f"tag view: {type(exc).__name__}: {exc} (block left unchanged)")
        return 0

    @staticmethod
    def _alloc_tag(rhs: ida_hexrays.cexpr_t) -> int | None:
        """Tag of ``CAML_ALLOC(n, tag)`` / ``caml_alloc*(n, tag)`` (None: not an allocation, -1: unknown tag)."""
        c = _strip(rhs)
        if c.op != ida_hexrays.cot_call:
            return None
        name = _callee(c)
        idx = 1 if name == ALLOC_HELPER else tags.allocator_tag_arg(name)
        if idx is None or c.a.size() <= idx:
            return None
        n = _num(c.a[idx])
        return int(n.numval()) if n is not None else -1

    def _block(self, blk: ida_hexrays.cblock_t) -> None:
        cur: dict[int, int] = {}  # var -> tag of the block it was assigned by an allocation call
        code: dict[int, str] = {}  # var -> symbol stored in its word 0
        young: dict[int, dict[int, ida_hexrays.cexpr_t]] = {}  # allocation pointer var -> {word: stored value}
        closures: list[tuple[ida_hexrays.cexpr_t, int]] = []  # (closinfo number node, var)
        cwords: dict[int, dict[int, ida_hexrays.cexpr_t]] = {}  # closure var -> {word: stored number} (S9: infix sets)
        cinfo: dict[int, int] = {}  # closure var -> value of its word 1 (the node is replaced below)
        for st in list(blk):
            if st.op != ida_hexrays.cit_expr or st.cexpr.op != ida_hexrays.cot_asg:
                if st.op in _BARRIERS:  # loops, labels, switches: nothing is known afterwards
                    cur.clear()
                    code.clear()
                    self._young_blocks(young)
                    young.clear()
                continue  # a plain ``if (young_ptr < limit) caml_call_gc();`` or a call changes nothing here
            asg = st.cexpr
            lhs = _strip(asg.x)
            if lhs.op == ida_hexrays.cot_var:  # v = alloc(...) / v = <anything>
                idx = lhs.v.idx
                tag = self._alloc_tag(asg.y)
                cur.pop(idx, None)
                code.pop(idx, None)
                if idx in young:
                    self._young_blocks({idx: young.pop(idx)})
                if tag is not None and tag >= 0:
                    cur[idx] = tag
                elif self.facts.is_young(lhs):
                    young[idx] = {}
                continue
            ref = _word_ref(lhs)
            if ref is None:
                continue
            var, word = ref
            rhs = _strip(asg.y)
            if var in cur:
                if word == 0 and rhs.op == ida_hexrays.cot_obj:
                    code[var] = pat.norm_name(ida_name.get_name(rhs.obj_ea) or "")
                elif word == 1 and cur[var] == CLOSURE_TAG and rhs.op == ida_hexrays.cot_num:
                    closures.append((rhs, var))
                    cinfo[var] = int(rhs.numval())
                if cur[var] == CLOSURE_TAG and rhs.op == ida_hexrays.cot_num:
                    cwords.setdefault(var, {})[word] = rhs
            elif var in young and rhs.op in (ida_hexrays.cot_num, ida_hexrays.cot_obj):
                young[var][word] = rhs
        for var, words in cwords.items():  # before the closure info nodes are replaced
            if var in cinfo:
                self._infix_members(words.get, cinfo[var])
        for num, var in closures:
            self._closinfo(num, code.get(var, ""))
        self._young_blocks(young)

    @staticmethod
    def _plausible_header(word: int) -> bool:
        h = header.decode_header(word)
        return h.color == 0 and 0 < h.wosize < (1 << 16)

    def _infix_members(self, word: Callable[[int], ida_hexrays.cexpr_t | None], info_word: int) -> None:
        """The other functions of a closure block (``let rec f .. and g ..``): the infix header word before each
        (``Make_header(3, Infix_tag)``) and its closure info (``CLOSINFO(1, 2)``). ``word(i)`` is the number stored
        in word ``i`` of the block (None: not a plain constant); ``info_word`` is word 1. Layout (cmm_helpers.ml
        ``make_closure_block``): ``code, closinfo, [full-application code if arity != 1]``, then per further
        function ``infix header, code, closinfo, [full-application code]``, then the environment at ``startenv``."""
        first = tags.as_closinfo(info_word)
        if first is None:
            return
        pos = 2 + (first.arity != 1)
        while pos + 2 < first.startenv:
            hdr, info = word(pos), word(pos + 2)
            if hdr is None or info is None:
                return
            h = header.decode_header(int(hdr.numval()) & abi.WORD_MASK)
            ci = tags.as_closinfo(int(info.numval()))
            if h.tag != abi.Tag.INFIX or h.wosize != pos + 1 or ci is None:
                return  # not the layout we know: leave every word of the rest alone
            self._replace_num(hdr, MAKE_HEADER_HELPER, [h.wosize, h.tag], tag_arg=1)
            self.headers += 1
            self._replace_num(info, CLOSINFO_HELPER, [ci.arity, ci.startenv])
            self.closinfo += 1
            pos += 3 + (ci.arity != 1)

    def _closinfo(self, num: ida_hexrays.cexpr_t, code_sym: str) -> None:
        helper = parse_helper(code_sym) if code_sym else None
        if helper is not None and helper.kind is HelperKind.CURRY_K:
            return  # a partial application: the closure view reads this word as a number
        info = tags.as_closinfo(int(num.numval()))
        if info is None:
            return
        self._replace_num(num, CLOSINFO_HELPER, [info.arity, info.startenv])
        self.closinfo += 1

    def _replace_num(self, num: ida_hexrays.cexpr_t, name: str, args: list[int], tag_arg: int | None = None) -> None:
        ea = num.ea
        cargs = [_int_num(a, num) for a in args]
        if tag_arg is not None:
            self._name(cargs[tag_arg])
        u64 = ida_typeinf.tinfo_t(ida_typeinf.BT_INT64 | ida_typeinf.BTMT_USIGNED)
        ctree.replace(num, _make_call(u64, name, cargs, ea))

    def _young_blocks(self, young: dict[int, dict[int, ida_hexrays.cexpr_t]]) -> None:
        """Inline allocation: the header word of every block (a combined allocation has several)
        and, for a closure, its closure info word."""
        for words in young.values():
            pos = 0
            while pos in words and words[pos].op == ida_hexrays.cot_num:
                w = int(words[pos].numval()) & abi.WORD_MASK
                if not self._plausible_header(w):
                    break
                h = header.decode_header(w)
                node = words[pos]
                if h.tag == CLOSURE_TAG and pos + 2 in words and words[pos + 2].op == ida_hexrays.cot_num:
                    sym = words.get(pos + 1)
                    name = pat.norm_name(ida_name.get_name(sym.obj_ea) or "") if sym is not None and sym.op == ida_hexrays.cot_obj else ""
                    base = pos + 1  # the closure's word i is the stored word base + i
                    self._infix_members(
                        lambda i, b=base, w=words: w[b + i] if b + i in w and w[b + i].op == ida_hexrays.cot_num else None,
                        int(words[pos + 2].numval()),
                    )
                    self._closinfo(words[pos + 2], name)
                self._replace_num(node, MAKE_HEADER_HELPER, [h.wosize, h.tag], tag_arg=1)
                self.headers += 1
                pos += 1 + h.wosize


def rewrite_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Rewrite one decompiled function in place; returns the number of changed expressions."""
    rw = _Rewriter(cfunc)
    rw.apply_to(cfunc.body, None)
    return rw.named + rw.closinfo + rw.headers


def name_cfunc(cfunc: ida_hexrays.cfunc_t) -> int:
    """Name the tag numbers of a finished function (number formats only: no node is replaced)."""
    rw = _Rewriter(cfunc, structural=False)
    rw.apply_to(cfunc.body, None)
    return rw.named


class _TagHooks(ida_hexrays.Hexrays_Hooks):
    def print_func(self, cfunc: ida_hexrays.cfunc_t, vp: Any) -> int:
        """The pass runs first or last among the CMAT_FINAL passes depending on the order in which the
        views were switched on (the last one installed runs first), and the int view rebuilds the
        comparisons it rewrites: names set before it ran are lost. This event comes after all of them;
        setting the number formats of nodes that already exist does not change the tree."""
        try:
            name_cfunc(cfunc)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"tag view: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        try:  # S9: Val_false / Val_true / Val_unit where the type is proven
            hexrays_values.name_cfunc(cfunc)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"tag view (values): {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        hexrays_stdlib.safe_comment_cfunc(cfunc)  # S1: ``// List.map : ..`` on calls of known Stdlib functions
        return 0

    def maturity(self, cfunc: ida_hexrays.cfunc_t, new_maturity: int) -> int:
        if new_maturity != ida_hexrays.CMAT_FINAL:
            return 0
        try:
            rewrite_cfunc(cfunc)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"tag view: {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        try:  # S9: Val_bool(cmp), Val_not(x)
            hexrays_values.rewrite_cfunc(cfunc)
        except Exception as exc:  # never raise into Hex-Rays
            log.error(f"tag view (values): {type(exc).__name__}: {exc} in function 0x{cfunc.entry_ea:X}")
        return 0


# --- public API -------------------------------------------------------------------------------------------
def is_installed() -> bool:
    return _hooks is not None


def install() -> bool:
    """Hook Hex-Rays (idempotent: every call unhooks and hooks anew from a clean state)."""
    global _hooks, _db
    if _hooks is not None:
        hxorder.detach("tags")
        _hooks = None
    _db = None
    if not ida_hexrays.init_hexrays_plugin():
        log.warn("tag view: Hex-Rays is not available")
        return False
    if _enum() is None:
        log.warn("tag view: the ocaml_tag enum could not be created")
        return False
    hexrays_values.forget()
    if not hexrays_values.OCamlImmEnum.plugin_initialize():
        log.warn("tag view: the ocaml_imm enum could not be created (Val_false names are off)")
    _hooks = _TagHooks()
    if not hxorder.attach("tags", _hooks):
        _hooks = None
        return False
    hexrays_payload.install()  # S9: String.length, Double_val, tag constants, Forward_val (same toggle)
    return True


def uninstall() -> None:
    global _hooks
    hexrays_payload.uninstall()
    if _hooks is not None:
        hxorder.detach("tags")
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
    from src.ida import hexrays_views

    hexrays_views.refresh_all()


def toggle() -> None:
    """Action: switch the tag names view on/off (persisted in the IDB)."""
    if is_installed():
        uninstall()
        _store(False)
        log.info("tag view: OFF")
    elif install():
        _store(True)
        log.info("tag view: ON")
    refresh_views()


def enable() -> bool:
    """Turn the view on and remember it (called by Identify All Units)."""
    if not install():
        return False
    _store(True)
    log.info("tag view: on")
    return True


__all__: list[Any] = ["install", "uninstall", "is_installed", "toggle", "restore", "enable",
                      "rewrite_cfunc", "OCamlTagEnum"]  # fmt: skip
