"""Pure model of ``match`` on variants as ocamlopt compiles it (Phase 2 / S3).

ocamlopt tests an OCaml value ``x`` in three ways (asmcomp/cmm_helpers.ml, ``transl_switch``
helpers; seen in ``tests/samples/src/s11_match.ml``):

* ``Is_long(x)`` (``x & 1``) separates the constant constructors (immediate, ``Val_long(k)``) from
  the block constructors;
* ``Long_val(x)`` (``x >> 1``) is compared / switched on among the constant constructors;
* ``Tag_val(x)`` (the header byte ``*(u8 *)(x - 8)``) is compared / switched on among the
  non-constant constructors (tags ``0 .. 243``: ``Obj.last_non_constant_constructor_tag``); the
  fields are then loaded with ``Field(x, i)``.

Constructor *names* are not in the binary, so the pass recovers the structure: which constants and
which tags are distinguished, and the arity of every block case (highest field index loaded in
it, plus one). This module holds the reasoning without any decompiler types: a condition tree of
:class:`Check` atoms, a per-variable :class:`State` (which kinds / constants / tags are still
possible) narrowed along ``if`` / ``switch`` branches, and the :class:`Table` that collects the
tests and field loads and renders the summary. ``src/modules/hexrays_match.py`` feeds it from the
ctree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable

from src.core import abi, tags

KIND_LONG, KIND_BLOCK = 1, 2
KIND_ALL = KIND_LONG | KIND_BLOCK
N_TAGS = abi.MAX_VARIANT_TAG + 1
ALL_TAGS = (1 << N_TAGS) - 1
N_LONGS = 256  # constant constructors are numbered 0 .. 255; a larger constant is clamped
ALL_LONGS = (1 << N_LONGS) - 1

Key = Hashable  # identifies the scrutinee (variable index + field path), chosen by the adapter


@dataclass(frozen=True, slots=True)
class State:
    """What a scrutinee may still be: a constant (``longs``), or a block of tag in ``tags``."""

    kind: int = KIND_ALL
    longs: int = ALL_LONGS
    tags: int = ALL_TAGS

    def meet(self, o: State) -> State:
        return State(self.kind & o.kind, self.longs & o.longs, self.tags & o.tags)

    def join(self, o: State) -> State:
        return State(self.kind | o.kind, self.longs | o.longs, self.tags | o.tags)


TOP = State()

_NEG = {"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "le": "gt", "gt": "le"}
_SWAP = {"eq": "eq", "ne": "ne", "lt": "gt", "gt": "lt", "le": "ge", "ge": "le"}  # a op b == b op' a
OPS = frozenset(_NEG)


@dataclass(frozen=True, slots=True)
class Check:
    """One atomic test of a scrutinee.

    ``what`` is ``"is_long"`` (``op`` ``"eq"`` = ``Is_long(x)``, ``"ne"`` = ``Is_block(x)``),
    ``"tag"`` (``Tag_val(x) op value``) or ``"long"`` (``Long_val(x) op value``). ``weak`` marks a
    test that does not prove by itself that the variable is a variant (``x == 3`` against an odd
    constant, ``x >> 1``): it only counts when a strong test of the same variable exists.
    """

    what: str
    op: str = "eq"
    value: int = 0
    weak: bool = False

    def negate(self) -> Check:
        if self.what == "is_long":
            return Check("is_long", "ne" if self.op == "eq" else "eq", 0, self.weak)
        return Check(self.what, _NEG[self.op], self.value, self.weak)

    def swapped(self) -> Check:
        """The same test written with the operands exchanged (``3 < Tag_val(x)``)."""
        return Check(self.what, _SWAP[self.op], self.value, self.weak)


def proves_variant(t: Check) -> bool:
    """Whether the test ``t`` is evidence that its variable is a variant (N15).

    ``Is_long`` / ``Is_block`` and ``Tag_val`` only exist on OCaml values of a type with blocks.
    ``Long_val(x) op k`` (equality or an ordered compare) is plain arithmetic on an ``int``
    (``if n > 3``, ``if n = 0``), so it never proves anything alone; it only decorates a variable
    that something else proved. A ``switch`` on ``Long_val`` is recorded by :meth:`Table.note_switch`
    (a jump table over constants: kept as evidence).
    """
    return t.what != "long" and not t.weak


def values_mask(op: str, k: int, n: int) -> int:
    """Bit set of the values ``v`` in ``0 .. n-1`` with ``v op k``."""
    full = (1 << n) - 1
    k = max(-1, min(k, n))
    below = (1 << max(k, 0)) - 1 if k >= 0 else 0  # v < k
    eq = (1 << k) if 0 <= k < n else 0
    return {
        "eq": eq, "ne": full & ~eq, "lt": below, "le": below | eq,
        "gt": full & ~(below | eq), "ge": full & ~below,
    }[op]  # fmt: skip


def region(t: Check) -> State:
    """The states in which ``t`` is true."""
    if t.what == "is_long":
        return State(KIND_LONG if t.op == "eq" else KIND_BLOCK)
    if t.what == "tag":
        return State(KIND_BLOCK, ALL_LONGS, values_mask(t.op, t.value, N_TAGS))
    return State(KIND_LONG, values_mask(t.op, t.value, N_LONGS), ALL_TAGS)


# --- conditions ------------------------------------------------------------------------------------
# A condition is None (unknown), ("atom", key, Check), ("not", c), ("and", [c...]) or ("or", [c...]).
Cond = tuple | None
Env = dict[Key, State]


def _narrow(env: Env, key: Key, t: Check, truth: bool) -> Env:
    out = dict(env)
    out[key] = env.get(key, TOP).meet(region(t if truth else t.negate()))
    return out


def join_env(a: Env, b: Env) -> Env:
    """Least upper bound: a variable constrained on one side only is unconstrained."""
    return {k: a[k].join(b[k]) for k in a.keys() & b.keys()}


def split(cond: Cond, env: Env) -> tuple[Env, Env]:
    """``(env when cond is true, env when cond is false)``."""
    if cond is None:
        return env, env
    tag = cond[0]
    if tag == "atom":
        return _narrow(env, cond[1], cond[2], True), _narrow(env, cond[1], cond[2], False)
    if tag == "not":
        t, f = split(cond[1], env)
        return f, t
    if tag == "and":
        cur, falses = env, []
        for c in cond[1]:
            cur, f = split(c, cur)
            falses.append(f)
        out_f = falses[0]
        for f in falses[1:]:
            out_f = join_env(out_f, f)
        return cur, out_f
    if tag == "or":
        cur, trues = env, []
        for c in cond[1]:
            t, cur = split(c, cur)
            trues.append(t)
        out_t = trues[0]
        for t in trues[1:]:
            out_t = join_env(out_t, t)
        return out_t, cur
    return env, env


def atoms(cond: Cond) -> list[tuple[Key, Check]]:
    """Every atom of a condition, left to right."""
    if cond is None:
        return []
    if cond[0] == "atom":
        return [(cond[1], cond[2])]
    if cond[0] == "not":
        return atoms(cond[1])
    return [a for c in cond[1] for a in atoms(c)]


# --- rendering ------------------------------------------------------------------------------------------
def runs(mask: int) -> list[tuple[int, int]]:
    """Maximal runs ``(lo, hi)`` of set bits."""
    out: list[tuple[int, int]] = []
    i = 0
    while mask >> i:
        if (mask >> i) & 1:
            j = i
            while (mask >> (j + 1)) & 1:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def spell(mask: int, top: int) -> str:
    """``0``, ``0..2``, ``>=3`` (a run that reaches bit ``top``), several runs joined by ``|``."""
    parts = []
    for lo, hi in runs(mask):
        if hi >= top:
            parts.append(f">={lo}")
        elif lo == hi:
            parts.append(str(lo))
        else:
            parts.append(f"{lo}..{hi}")
    return "|".join(parts)


def refine(universe: int, masks: list[int]) -> list[int]:
    """Partition ``universe`` into the classes of values that no mask tells apart."""
    parts = [universe] if universe else []
    for m in masks:
        nxt = []
        for p in parts:
            for q in (p & m, p & ~m):
                if q:
                    nxt.append(q)
        parts = nxt
    return sorted(parts, key=lambda p: (p & -p))


def val_long_index(c: int) -> int | None:
    """Constant constructor number of a tagged immediate (``2k + 1``), or None."""
    return (c - 1) // 2 if c >= 1 and c & 1 else None


@dataclass(slots=True)
class _Info:
    first: object = None  # statement handle of the first test (the comment goes there)
    strong: bool = False
    seen_long: bool = False  # an Is_long / Long_val test or a switch on it
    seen_block: bool = False  # an Is_long / Tag_val test or a switch on it
    long_masks: list[int] = None  # type: ignore[assignment]
    tag_masks: list[int] = None  # type: ignore[assignment]
    domain_tags: int = ALL_TAGS  # trimmed by a switch without ``default`` (a jump table)
    domain_longs: int = ALL_LONGS
    accesses: list[tuple[int, int]] = None  # type: ignore[assignment]  # (tags mask, field index)

    def __post_init__(self) -> None:
        self.long_masks, self.tag_masks, self.accesses = [], [], []


@dataclass(frozen=True, slots=True)
class Case:
    """One distinguished class of values: ``mask`` (bit set) and, for blocks, the arity read."""

    mask: int
    arity: int | None = None


@dataclass(frozen=True, slots=True)
class Summary:
    consts: tuple[Case, ...]  # () when constants are never told apart
    has_consts: bool
    blocks: tuple[Case, ...]
    has_blocks: bool
    informative: bool  # more than a bare ``Is_long`` test: constants / tags told apart, or arities read


class Table:
    """Collects the tests of every scrutinee of one function and renders their summaries."""

    def __init__(self) -> None:
        self.info: dict[Key, _Info] = {}

    def _get(self, key: Key) -> _Info:
        i = self.info.get(key)
        if i is None:
            i = self.info[key] = _Info()
        return i

    def note_atom(self, key: Key, t: Check, handle: object) -> None:
        i = self._get(key)
        proves = proves_variant(t)
        if i.first is None and proves:
            i.first = handle
        i.strong |= proves
        r = region(t)
        if t.what == "is_long":
            i.seen_long = i.seen_block = True
        elif t.what == "tag":
            i.seen_block = True
            i.tag_masks.append(r.tags)
        else:
            i.seen_long = True
            i.long_masks.append(r.longs)

    def note_cond(self, cond: Cond, handle: object) -> None:
        for key, t in atoms(cond):
            self.note_atom(key, t, handle)

    def note_switch(self, key: Key, what: str, cases: list[tuple[int, ...]], handle: object) -> None:
        """A ``switch`` on ``Tag_val(x)`` / ``Long_val(x)``; ``cases`` = value tuples (``()`` = default)."""
        i = self._get(key)
        if i.first is None:
            i.first = handle
        i.strong = True
        n = N_TAGS if what == "tag" else N_LONGS
        masks = [sum(1 << v for v in vs if 0 <= v < n) for vs in cases if vs]
        if what == "tag":
            i.seen_block = True
            i.tag_masks += masks
            if all(cases) and masks:  # no default: ocamlopt jump table, tags above the last do not exist
                i.domain_tags = (1 << (max(v for vs in cases for v in vs) + 1)) - 1
        else:
            i.seen_long = True
            i.long_masks += masks
            if all(cases) and masks:
                i.domain_longs = (1 << (max(v for vs in cases for v in vs) + 1)) - 1

    def note_access(self, key: Key, env: Env, index: int) -> None:
        """``Field(key, index)`` loaded where the scrutinee is in ``env``."""
        st = env.get(key, TOP)
        if st.kind & KIND_BLOCK:
            self._get(key).accesses.append((st.tags, index))

    def arity_of(self, key: Key, cell: int) -> int | None:
        best = 0
        for mask, idx in self.info[key].accesses:
            if cell & ~mask == 0 and idx + 1 > best:
                best = idx + 1
        return best or None

    def summary(self, key: Key) -> Summary | None:
        i = self.info.get(key)
        if i is None or not i.strong:
            return None
        consts = tuple(Case(c) for c in refine(i.domain_longs, i.long_masks)) if i.long_masks else ()
        tag_cells = refine(i.domain_tags, i.tag_masks)
        blocks = tuple(Case(c, self.arity_of(key, c)) for c in tag_cells)
        informative = bool(i.tag_masks or i.long_masks or any(c.arity for c in blocks))
        return Summary(consts, i.seen_long, blocks, i.seen_block, informative)

    def record_fields(self, key: Key) -> list[int]:
        """Distinct field indexes read from ``key`` when no test of it exists (a record / tuple)."""
        i = self.info.get(key)
        if i is None or i.strong:
            return []
        return sorted({idx for _, idx in i.accesses})

    def case_text(self, key: Key, what: str, value: int) -> str:
        """Comment of one ``case`` label."""
        if what == "long":
            return f"constant ctor {value}"
        if tags.is_special_tag(value) and (name := tags.tag_name(value)) is not None:
            return name  # Lazy_tag, Closure_tag ...: the S8 / S9 name wins over "block tag 246"
        i = self.info[key]
        cell = next((c for c in refine(i.domain_tags, i.tag_masks) if c >> value & 1), 1 << value)
        a = self.arity_of(key, cell)
        return f"block tag {value}" + (f", arity {a}" if a else "")


def format_record(name: str, fields: list[int]) -> str:
    """``record a0: block of >= 4 fields (reads 0..3)`` for a variable that is only read as a block."""
    top = max(fields) + 1
    return f"record {name}: block of >= {top} fields (reads {', '.join(str(i) for i in sorted(set(fields)))})"


def _tags_text(c: Case) -> str:
    sp = spell(c.mask, N_TAGS - 1)
    head = f"tag {sp}" if sp.isdigit() else f"tags {sp}"
    return head + (f" (arity {c.arity})" if c.arity else "")


def format_summary(name: str, s: Summary) -> str:
    """``match a0: constant ctors {0, >=1}; blocks: tag 0 (arity 1), tags >=1 (arity 2)``."""
    parts = []
    if s.has_consts:
        if len(s.consts) > 1:
            parts.append("constant ctors {" + ", ".join(spell(c.mask, N_LONGS - 1) for c in s.consts) + "}")
        else:
            parts.append("constant ctors")
    if s.has_blocks:
        if len(s.blocks) == 1 and s.blocks[0].mask == ALL_TAGS:  # no tag told apart
            a = s.blocks[0].arity
            parts.append("blocks" + (f" (arity {a})" if a else ""))
        else:
            parts.append("blocks: " + ", ".join(_tags_text(c) for c in s.blocks))
    return f"match {name}: " + "; ".join(parts)
