"""Tagged-integer "untagging" of decompiled expressions (WP2.5). Pure: no ``ida_*`` (contract C1).

OCaml ints are stored tagged, ``n -> 2n+1`` (ABI doc 1), so ocamlopt emits ``x + y - 1`` for
``x + y``, ``(a - 1) * (b >> 1) + 1`` for ``a * b`` ... Hex-Rays additionally folds and reorders
the constants (``a1 + a0 + a2 - 2`` for ``a + b + c``). This module recognises those shapes on a
tiny expression IR and rewrites them to the runtime-macro notation:

======================================  ==============================================
machine shape                           displayed as
======================================  ==============================================
``x + y - 1``, ``a1 + a0 + a2 - 2``     ``ml_add(x, y)``, ``ml_add(ml_add(a1, a0), a2)``
``n - 2``                               ``ml_sub(n, Val_long(1))``
``(a - 1) * (b >> 1) + 1``              ``ml_mul(a, b)``
``2 * n - 1``                           ``ml_mul(n, Val_long(2))``
``2 * ((a >> 1) / (b >> 1)) + 1``       ``ml_div(a, b)``  (``ml_mod`` for ``%``)
``x >> 1``                              ``Long_val(x)``
``2 * r + 1`` (``r`` untagged)          ``Val_long(r)``
``n > 7``, ``n == 1`` (n an int)        ``Long_val(n) > 3``, ``Long_val(n) == 0``
``v & 1`` / ``!(v & 1)``                ``Is_long(v)`` / ``Is_block(v)``
``*(u8 *)(v - 8)``                      ``Tag_val(v)``
``*(u64 *)(v - 8)``, ``... >> 10``      ``Hd_val(v)``, ``Wosize_val(v)``
``(hdr >> 9) <=u i`` (bound check)      ``Wosize_val(v) <=u Long_val(i)``
``*(u64 *)(a + 4 * i - 4)``             ``Field(a, Long_val(i))``
======================================  ==============================================

Soundness first: a rewrite fires only when the operands are *known* word-sized OCaml values
(``Atom`` of kind ``value``, calls, field loads from a value) and the shape is evident (several
operands, a constant that cannot be a field offset, or an operand already proven to be an int
elsewhere in the function). Pointer arithmetic is never touched: sums that are the address of a
load or are cast to a pointer are only searched for the exact ``Field`` pattern, and an operand
of pointer kind poisons the whole form. ``rewrite`` returns the *same object* when nothing
changed, so adapters can detect untouched subtrees by identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from src.core import abi

# --- operand kinds -------------------------------------------------------------------------
K_VALUE = "value"  # a variable declared as OCaml ``value``: an int or a block pointer
K_RAW = "raw"  # a local explicitly identified as an untagged OCaml integer
K_WORD = "word"  # other word-sized result, e.g. the return value of a call
K_PTR = "ptr"  # typed pointer (poisons arithmetic)
K_DOMAIN = "domain"  # r14 / Caml_state: its extra_params slots hold arguments 11+
K_OTHER = "other"  # anything else (raw ints, tag bytes, floats...): never rewritten

# --- contexts ------------------------------------------------------------------------------
VAL = "val"  # ordinary value
COND = "cond"  # boolean condition (if / while / && / || / !)
ADDR = "addr"  # address of a load, or something cast to a pointer

# --- helper names (OCaml runtime macros: runtime/caml/mlvalues.h, plus ml_* for arithmetic) ----
VAL_LONG, LONG_VAL = "Val_long", "Long_val"
IS_LONG, IS_BLOCK = "Is_long", "Is_block"
TAG_VAL, HD_VAL, WOSIZE_VAL = "Tag_val", "Hd_val", "Wosize_val"
FIELD, DOUBLE_FLAT_FIELD = "Field", "Double_flat_field"
ML_ADD, ML_SUB, ML_MUL, ML_DIV, ML_MOD, ML_NEG = (
    "ml_add", "ml_sub", "ml_mul", "ml_div", "ml_mod", "ml_neg",
)

# return classes of Call nodes
R_VALUE = "value"  # tagged/pointer OCaml value
R_RAW = "raw"  # untagged machine integer
R_BOOL = "bool"

SIGNED_REL = ("<", "<=", ">", ">=")
UNSIGNED_REL = ("u<", "u<=", "u>", "u>=")
EQ_OPS = ("==", "!=")
CMP_OPS = SIGNED_REL + UNSIGNED_REL + EQ_OPS
_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "u<": "u>", "u<=": "u>=", "u>": "u<",
         "u>=": "u<=", "==": "==", "!=": "!="}
DIV_OPS = ("/", "u/", "%", "u%")  # signed/unsigned div and mod


# --- IR --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Atom:
    """Opaque leaf (variable, call result, anything the adapter does not model).

    ``key`` identifies *variables* (equal keys = same variable); atoms with ``key=None`` are
    never merged (two calls are two calls).
    """

    kind: str
    key: Any = None


@dataclass(frozen=True)
class Num:
    value: int


@dataclass(frozen=True)
class Bin:
    """``op``: + - * << >> (arithmetic shr) >>> (logical shr) & | ^ / u/ % u% == != < <= > >=
    u< u<= u> u>= && ||"""

    op: str
    a: Any
    b: Any


@dataclass(frozen=True)
class Un:
    op: str  # '-' or '!'
    a: Any


@dataclass(frozen=True)
class Load:
    addr: Any
    size: int
    fp: bool = False


@dataclass(frozen=True)
class Cast:
    a: Any
    size: int
    ptr: bool = False


@dataclass(frozen=True)
class Call:
    """A helper call produced by the rewriter (``Long_val(x)``, ``ml_add(a, b)``...)."""

    name: str
    args: tuple
    ret: str = R_VALUE


@dataclass
class Env:
    proven: frozenset = frozenset()  # keys of variables known to hold OCaml ints
    evidence: set = field(default_factory=set)  # filled by rewrite(): variables shown to be ints
    word_size: int = abi.WORD_SIZE
    # byte range [lo, hi) of ``Caml_state->extra_params`` (arguments 11+ of OCaml calls), if known
    extra_params: tuple[int, int] | None = None
    # id(rebuilt node) -> the node it was rebuilt from (lets adapters recover the source object)
    derived: dict = field(default_factory=dict)
    keep: list = field(default_factory=list)  # keeps rebuilt nodes alive so ids stay unique
    # id(node built by a rule) -> the expression the rule fired on (its address / jump context:
    # a rebuilt condition must keep the ``ea`` of the node it replaces, N7)
    source: dict = field(default_factory=dict)


# --- linear forms ----------------------------------------------------------------------------
@dataclass
class _Prod:
    """Tagged product term: ``(A >> 1) * (B - 1) + 1`` is ``ml_mul(B, A)``."""

    a: Any  # IR, a tagged expression (the operand that was untagged)
    b: "_Lin"  # the tagged operand ``B`` (already includes the ``+1``)


@dataclass
class _Lin:
    terms: list  # [[coef, leaf]], leaf is IR or _Prod
    const: int = 0
    cancelled_raw: bool = False  # equal explicitly raw local terms removed by _merge
    unsafe: bool = False  # zero coefficient could otherwise erase an evaluated expression


def _is_num(e: Any, v: int | None = None) -> bool:
    return isinstance(e, Num) and (v is None or e.value == v)


def _strip(e: Any, word_size: int) -> Any:
    """Drop integer casts that keep the full word (``(unsigned __int64)x``)."""
    while isinstance(e, Cast) and not e.ptr and e.size == word_size:
        e = e.a
    return e


def _strip_ptr(e: Any, word_size: int) -> Any:
    while isinstance(e, Cast) and (e.ptr or e.size == word_size):
        e = e.a
    return e


def _linearize(e: Any, scale: int, lin: _Lin, env: Env) -> None:
    if scale == 0:
        lin.unsafe = True
        return
    e = _strip(e, env.word_size)
    if isinstance(e, Num):
        lin.const += scale * e.value
    elif isinstance(e, Bin) and e.op == "+":
        _linearize(e.a, scale, lin, env)
        _linearize(e.b, scale, lin, env)
    elif isinstance(e, Bin) and e.op == "-":
        _linearize(e.a, scale, lin, env)
        _linearize(e.b, -scale, lin, env)
    elif isinstance(e, Un) and e.op == "-":
        _linearize(e.a, -scale, lin, env)
    elif isinstance(e, Bin) and e.op == "*" and _is_num(_strip(e.b, env.word_size)):
        _linearize(e.a, scale * _strip(e.b, env.word_size).value, lin, env)
    elif isinstance(e, Bin) and e.op == "*" and _is_num(_strip(e.a, env.word_size)):
        _linearize(e.b, scale * _strip(e.a, env.word_size).value, lin, env)
    elif isinstance(e, Bin) and e.op == "<<" and _is_num(e.b) and 0 <= e.b.value < 8:
        _linearize(e.a, scale << e.b.value, lin, env)
    elif isinstance(e, Bin) and e.op == "*" and (prod := _match_product(e, env)) is not None:
        # P = (A >> 1) * (B - 1) = tagged(a*b) - 1: a tagged term plus a constant of -1
        lin.terms.append([scale, prod])
        lin.const -= scale
    else:
        lin.terms.append([scale, e])


def _lin_of(e: Any, env: Env) -> _Lin:
    lin = _Lin([], 0)
    _linearize(e, 1, lin, env)
    _merge(lin)
    return lin


def _merge(lin: _Lin) -> None:
    out: list = []
    for coef, leaf in lin.terms:
        if isinstance(leaf, Atom) and leaf.key is not None:
            for t in out:
                if t[1] == leaf:
                    t[0] += coef
                    break
            else:
                out.append([coef, leaf])
        else:
            out.append([coef, leaf])
    lin.cancelled_raw = any(t[0] == 0 and isinstance(t[1], Atom) and t[1].kind == K_RAW
                            for t in out)
    lin.terms = [t for t in out if t[0] != 0]


def _match_product(e: Bin, env: Env) -> _Prod | None:
    """``(A >> 1) * (B - 1)`` in either operand order, with A and B tagged."""
    for x, y in ((e.a, e.b), (e.b, e.a)):
        x = _strip(x, env.word_size)
        if isinstance(x, Bin) and x.op == ">>" and _is_num(x.b, 1):
            ly = _lin_of(y, env)
            ly.const += 1  # y = B - 1
            if ly.terms and _tagged_ok(ly, env) and _cls(x.a, env) == "T":
                return _Prod(x.a, ly)
    return None


def _value_field(e: Load, env: Env) -> bool:
    """A word load ``*(v + off)`` whose base is a ``value`` variable (a field of an OCaml
    block), excluding the header slot."""
    if e.size != env.word_size or e.fp:
        return False
    lin = _lin_of(_strip_ptr(e.addr, env.word_size), env)
    if lin.unsafe or len(lin.terms) != 1 or lin.terms[0][0] != 1:
        return False
    base = lin.terms[0][1]
    if not isinstance(base, Atom):
        return False
    if base.kind == K_DOMAIN:
        lo, hi = env.extra_params or (0, 0)
        return lo <= lin.const < hi and (lin.const - lo) % env.word_size == 0
    return (base.kind == K_VALUE and lin.const != -abi.HEADER_SIZE
            and lin.const % env.word_size == 0)


def _cls(e: Any, env: Env) -> str:
    """'T' tagged value, 'R' raw int, 'N' number, 'P' pointer, '?' unknown."""
    e = _strip(e, env.word_size)
    if isinstance(e, Num):
        return "N"
    if isinstance(e, _Prod):
        return "T"
    if isinstance(e, Atom):
        return {K_VALUE: "T", K_RAW: "R", K_WORD: "T", K_PTR: "P"}.get(e.kind, "?")
    if isinstance(e, Cast):
        return "P" if e.ptr else "?"
    if isinstance(e, Load):
        return "T" if _value_field(e, env) else "?"
    if isinstance(e, Call):
        return {R_VALUE: "T", R_RAW: "R"}.get(e.ret, "?")
    if isinstance(e, Bin) and e.op == ">>" and _is_num(e.b, 1):
        return "R" if _cls(e.a, env) == "T" else "?"
    if isinstance(e, Bin) and e.op in DIV_OPS:
        ca, cb = _cls(e.a, env), _cls(e.b, env)
        return "R" if {ca, cb} <= {"R", "N"} and "R" in (ca, cb) else "?"
    if isinstance(e, (Bin, Un)) and getattr(e, "op", None) in ("+", "-", "*", "<<"):
        lin = _lin_of(e, env)
        if lin.unsafe or not lin.terms or (len(lin.terms) == 1 and lin.terms[0][1] is e):
            return "?"  # an opaque product / shift: not an arithmetic form
        if _tagged_ok(lin, env) or _retag_ok(lin, env):
            return "T"
        if all(_cls(leaf, env) == "R" for _, leaf in lin.terms):
            return "R"
    return "?"


def _tagged_ok(lin: _Lin, env: Env) -> bool:
    if lin.unsafe or not lin.terms or any(_cls(leaf, env) != "T" for _, leaf in lin.terms):
        return False
    return (sum(c for c, _ in lin.terms) + lin.const) % 2 == 1


def _retag_ok(lin: _Lin, env: Env) -> bool:
    """``2*r1 + 2*r2 + ... + (2k+1)`` with every ``r`` an untagged int: ``Val_long(...)``."""
    return (not lin.unsafe and (bool(lin.terms) or lin.cancelled_raw)
            and all(_cls(leaf, env) == "R" and c % 2 == 0
                    for c, leaf in lin.terms)
            and lin.const % 2 == 1)


def _atoms(lin: _Lin) -> Iterable[Atom]:
    for _, leaf in lin.terms:
        if isinstance(leaf, Atom) and leaf.kind == K_VALUE and leaf.key is not None:
            yield leaf
        elif isinstance(leaf, _Prod):
            yield from _atoms(leaf.b)
            yield from (a for a in [_leaf_atom(leaf.a, None)] if a is not None)


def _leaf_atom(e: Any, env: Env | None) -> Atom | None:
    e = _strip(e, abi.WORD_SIZE)
    return e if isinstance(e, Atom) and e.kind == K_VALUE and e.key is not None else None


def _evident(lin: _Lin, env: Env, record: bool = True) -> bool:
    """Is it certain enough that this is OCaml int arithmetic (not pointer arithmetic)?"""
    if lin.unsafe:
        return False
    n = sum(2 if isinstance(leaf, _Prod) else 1 for _, leaf in lin.terms)
    ok = n >= 2
    if not ok and n == 1:
        coef, leaf = lin.terms[0]
        if isinstance(leaf, _Prod):
            ok = True
        elif coef == 1 and lin.const % env.word_size == 0:
            # ``v + 8k`` is a field address; only an int when the variable is proven one
            ok = isinstance(leaf, Atom) and leaf.key in env.proven
        else:
            ok = True
    if ok and record:
        env.evidence.update(a.key for a in _atoms(lin))
    return ok


# --- constructors ----------------------------------------------------------------------------
def _call(name: str, *args: Any, ret: str = R_VALUE) -> Call:
    return Call(name, tuple(args), ret)


def _val_long(k: int) -> Call:
    return _call(VAL_LONG, Num(k))


def _long_val(e: Any) -> Call:
    return _call(LONG_VAL, e, ret=R_RAW)


# --- rendering of linear forms ---------------------------------------------------------------
def _render_leaf(leaf: Any, env: Env) -> Any:
    if isinstance(leaf, _Prod):
        return _call(ML_MUL, _render_tagged(leaf.b, env), rewrite(leaf.a, env))
    return rewrite(leaf, env)


def _render_tagged(lin: _Lin, env: Env) -> Any:
    k = (sum(c for c, _ in lin.terms) + lin.const - 1) // 2
    pos: list = []
    neg: list = []
    for coef, leaf in lin.terms:
        t = _render_leaf(leaf, env)
        if abs(coef) != 1:
            t = _call(ML_MUL, t, _val_long(abs(coef)))
        (pos if coef > 0 else neg).append(t)
    if pos:
        acc = pos[0]
        for t in pos[1:]:
            acc = _call(ML_ADD, acc, t)
    elif k == 0 and len(neg) == 1:
        return _call(ML_NEG, neg[0])
    else:
        acc = _val_long(0)
    for t in neg:
        acc = _call(ML_SUB, acc, t)
    if k > 0:
        acc = _call(ML_ADD, acc, _val_long(k))
    elif k < 0:
        acc = _call(ML_SUB, acc, _val_long(-k))
    return acc


def _raw_sum(lin: _Lin, env: Env) -> Any:
    """Raw (untagged) sum ``sum(coef/2 * r) + (const-1)/2`` as C operators."""
    acc: Any = None
    for coef, leaf in lin.terms:
        c = coef // 2
        t = rewrite(leaf, env)
        if abs(c) != 1:
            t = Bin("*", t, Num(abs(c)))
        if acc is None:
            acc = t if c > 0 else Un("-", t)
        else:
            acc = Bin("+" if c > 0 else "-", acc, t)
    k = (lin.const - 1) // 2
    if acc is None:
        return Num(k)
    if k:
        acc = Bin("+" if k > 0 else "-", acc, Num(abs(k)))
    return acc


def _render_retag(lin: _Lin, env: Env) -> Any:
    raw = _raw_sum(lin, env)
    if (isinstance(raw, Bin) and raw.op in ("/", "%", "u/", "u%")
            and isinstance(raw.a, Call) and raw.a.name == LONG_VAL
            and isinstance(raw.b, Call) and raw.b.name == LONG_VAL):
        name = ML_DIV if raw.op in ("/", "u/") else ML_MOD
        return _call(name, raw.a.args[0], raw.b.args[0])
    return _call(VAL_LONG, raw)


# --- rule helpers ----------------------------------------------------------------------------
def _header_of(e: Any, size: int, env: Env) -> Atom | None:
    """The base ``v`` of a load of ``size`` bytes at ``v - HEADER_SIZE``."""
    if not isinstance(e, Load) or e.size != size or e.fp:
        return None
    lin = _lin_of(_strip_ptr(e.addr, env.word_size), env)
    if (not lin.unsafe and len(lin.terms) == 1 and lin.terms[0][0] == 1
            and lin.const == -abi.HEADER_SIZE
            and isinstance(lin.terms[0][1], Atom)
            and lin.terms[0][1].kind in (K_VALUE, K_WORD)):
        return lin.terms[0][1]
    return None


def _band1(e: Any, env: Env) -> Any | None:
    """``x & 1`` over a word-sized OCaml value: returns ``x``."""
    e = _strip(e, env.word_size)
    if isinstance(e, Bin) and e.op == "&":
        for x, c in ((e.a, e.b), (e.b, e.a)):
            if _is_num(c, 1):
                x = _strip(x, env.word_size)
                if (_cls(x, env) == "T" and not isinstance(x, Num)) or (
                        isinstance(x, Load) and x.size == env.word_size and not x.fp):
                    return x
    return None


def _wosize_cmp(e: Bin, env: Env) -> Any | None:
    """``(hdr >>u 9) <=u i``: ocamlopt's array bound check on a tagged index (see 5.4 cmm
    ``(checkbound (>>u (load (+a a -8)) 9) i)``)."""
    if e.op not in UNSIGNED_REL:
        return None
    for h, t, op in ((e.a, e.b, e.op), (e.b, e.a, _FLIP[e.op])):
        h = _strip(h, env.word_size)
        if (isinstance(h, Bin) and h.op in (">>", ">>>")
                and _is_num(h.b, abi.HEADER_WOSIZE_SHIFT - 1)):
            base = _header_of(_strip(h.a, env.word_size), env.word_size, env)
            if base is not None and _cls(t, env) == "T":
                # h = 2w (+ colour bit): h <= t, h < t  <=>  w <= i ; h > t, h >= t  <=>  w > i
                new = "u<=" if op in ("u<=", "u<") else "u>"
                env.evidence.update(k for k in (_key_of(t),) if k is not None)
                return Bin(new, _call(WOSIZE_VAL, base, ret=R_RAW), _long_val(rewrite(_strip(t, env.word_size), env)))
    return None


def _key_of(e: Any) -> Any:
    e = _strip(e, abi.WORD_SIZE)
    return e.key if isinstance(e, Atom) and e.kind == K_VALUE else None


def _cmp_const(e: Bin, env: Env) -> Any | None:
    """``n > 7`` -> ``Long_val(n) > 3`` for a tagged ``n`` and an odd (tagged) constant."""
    if e.op not in CMP_OPS:
        return None
    x, c, op = e.a, _strip(e.b, env.word_size), e.op
    if not isinstance(c, Num):
        x, c, op = e.b, _strip(e.a, env.word_size), _FLIP[e.op]
        if not isinstance(c, Num):
            return None
    if c.value % 2 == 0 or not -(1 << 62) <= c.value < (1 << 62):
        return None
    x = _strip(x, env.word_size)
    cls = _cls(x, env)
    if cls != "T" or isinstance(x, Num):
        return None
    if isinstance(x, (Bin, Un)):  # compound: _cls already demanded a valid tagged form...
        lin = _lin_of(x, env)
        if not (_retag_ok(lin, env) or _evident(lin, env, record=False)):
            return None
    elif op in EQ_OPS:  # n == 1 might be `l == []`: only for variables proven to be ints
        if not (isinstance(x, Atom) and x.key in env.proven):
            return None
    elif isinstance(x, Atom) and x.kind == K_VALUE:
        env.evidence.add(x.key)
    if op in UNSIGNED_REL and c.value < 0:
        return None
    return Bin(op, _long_val(rewrite(x, env)), Num((c.value - 1) // 2))


def _is_block_test(e: Any, env: Env) -> Any | None:
    """Is_long / Is_block forms (e.g. ``(x & 1) != 0``, ``!(x & 1)``)."""
    if isinstance(e, Bin) and e.op in EQ_OPS and _is_num(_strip(e.b, env.word_size), 0):
        x = _band1(e.a, env)
        if x is not None:
            return _call(IS_LONG if e.op == "!=" else IS_BLOCK, rewrite(x, env), ret=R_BOOL)
    if isinstance(e, Un) and e.op == "!":
        x = _band1(e.a, env)
        if x is not None:
            return _call(IS_BLOCK, rewrite(x, env), ret=R_BOOL)
    return None


def _rw_load(e: Load, env: Env) -> Any | None:
    ws = env.word_size
    base = _header_of(e, ws, env)
    if base is not None:
        return _call(HD_VAL, base, ret=R_RAW)
    base = _header_of(e, 1, env)
    if base is not None:
        return _call(TAG_VAL, base, ret=R_RAW)
    if e.size == ws:
        lin = _lin_of(_strip_ptr(e.addr, ws), env)
        half = ws // 2  # 8*i = 4*(2i+1) - 4
        if not lin.unsafe and len(lin.terms) == 2 and lin.const == -half:
            by = {c: leaf for c, leaf in lin.terms}
            b, i = by.get(1), by.get(half)
            if (b is not None and i is not None and len(by) == 2
                    and isinstance(b, Atom) and b.kind in (K_VALUE, K_WORD)
                    and _cls(i, env) == "T"):
                if isinstance(i, Atom) and i.kind == K_VALUE:
                    env.evidence.add(i.key)
                return _call(DOUBLE_FLAT_FIELD if e.fp else FIELD, b,
                             _long_val(rewrite(i, env)),
                             ret=R_RAW if e.fp else R_VALUE)
    return None


# --- the rewriter ----------------------------------------------------------------------------
def rewrite(e: Any, env: Env, ctx: str = VAL) -> Any:
    """Rewrite ``e``; returns ``e`` itself when no rule applies anywhere inside."""
    r = _rule(e, env, ctx)
    if r is not None:
        if r is not e:
            env.source.setdefault(id(r), e)
            env.keep.append(r)
        return r
    return _descend(e, env, ctx)


def _rule(e: Any, env: Env, ctx: str) -> Any | None:
    ws = env.word_size
    if isinstance(e, Load):
        return _rw_load(e, env)
    if isinstance(e, Cast) and not e.ptr and e.size == 1:
        base = _header_of(_strip(e.a, ws), ws, env)  # (u8)*(u64*)(v-8)
        if base is not None:
            return _call(TAG_VAL, base, ret=R_RAW)
    if isinstance(e, Un) and e.op == "!":
        return _is_block_test(e, env)
    if not isinstance(e, (Bin, Un)):
        return None
    if isinstance(e, Bin):
        if (r := _is_block_test(e, env)) is not None:
            return r
        if ctx == COND and (x := _band1(e, env)) is not None:
            return _call(IS_LONG, rewrite(x, env), ret=R_BOOL)
        if (r := _wosize_cmp(e, env)) is not None:
            return r
        if (r := _cmp_const(e, env)) is not None:
            return r
        if e.op in (">>", ">>>") and _is_num(e.b, abi.HEADER_WOSIZE_SHIFT):
            base = _header_of(_strip(e.a, ws), ws, env)
            if base is not None:
                return _call(WOSIZE_VAL, base, ret=R_RAW)
        if e.op == ">>" and _is_num(e.b, 1) and _cls(e.a, env) == "T" \
                and not isinstance(_strip(e.a, ws), Num):
            x = _strip(e.a, ws)
            if isinstance(x, (Bin, Un)):
                if not _evident(_lin_of(x, env), env, record=False):
                    return None
            elif isinstance(x, Atom) and x.kind == K_VALUE:
                env.evidence.add(x.key)
            return _long_val(rewrite(x, env))
    if ctx != ADDR and e.op in ("+", "-", "*", "<<"):
        lin = _lin_of(e, env)
        if _retag_ok(lin, env):
            return _render_retag(lin, env)
        if _tagged_ok(lin, env) and _evident(lin, env):
            return _render_tagged(lin, env)
    return None


def _descend(e: Any, env: Env, ctx: str) -> Any:
    out: Any
    if isinstance(e, Bin):
        cctx = COND if e.op in ("&&", "||") else (ADDR if ctx == ADDR and e.op in ("+", "-") else VAL)
        a, b = rewrite(e.a, env, cctx), rewrite(e.b, env, cctx)
        out = e if a is e.a and b is e.b else Bin(e.op, a, b)
    elif isinstance(e, Un):
        a = rewrite(e.a, env, COND if e.op == "!" else VAL)
        out = e if a is e.a else Un(e.op, a)
    elif isinstance(e, Load):
        a = rewrite(e.addr, env, ADDR)
        out = e if a is e.addr else Load(a, e.size, e.fp)
    elif isinstance(e, Cast):
        a = rewrite(e.a, env, ADDR if e.ptr else ctx)
        out = e if a is e.a else Cast(a, e.size, e.ptr)
    elif isinstance(e, Call):
        args = tuple(rewrite(x, env) for x in e.args)
        out = e if all(x is y for x, y in zip(args, e.args)) else Call(e.name, args, e.ret)
    else:
        out = e
    if out is not e:
        env.derived[id(out)] = e
        env.keep.append(out)
    return out


def infer_proven(
    items: Iterable[tuple[Any, str]],
    copies: Iterable[tuple[Any, Any]] = (),
    *,
    word_size: int = abi.WORD_SIZE,
    extra_params: tuple[int, int] | None = None,
) -> frozenset:
    """Variables shown to hold OCaml ints by evident uses in the ``(expr, ctx)`` roots of a
    whole function, closed under simple copies ``dst = src`` (key pairs, both directions)."""
    env = Env(word_size=word_size, extra_params=extra_params)
    for e, ctx in items:
        rewrite(e, env, ctx)
    proven = set(env.evidence)
    pairs = list(copies)
    changed = True
    while changed:
        changed = False
        for a, b in pairs:
            if (a in proven) != (b in proven):
                proven.update((a, b))
                changed = True
    return frozenset(proven)


def show(e: Any) -> str:
    """Debug / test rendering of an IR tree as C-like text."""
    if isinstance(e, Atom):
        return str(e.key if e.key is not None else f"<{e.kind}>")
    if isinstance(e, Num):
        return str(e.value)
    if isinstance(e, Bin):
        return f"({show(e.a)} {e.op} {show(e.b)})"
    if isinstance(e, Un):
        return f"{e.op}{show(e.a)}"
    if isinstance(e, Load):
        return f"*{e.size}[{show(e.addr)}]"
    if isinstance(e, Cast):
        return f"({'ptr' if e.ptr else 'int'}{e.size}){show(e.a)}"
    if isinstance(e, Call):
        return f"{e.name}({', '.join(show(x) for x in e.args)})"
    return repr(e)
