"""Function arity decision: merge evidence from several sources (WP2.1, absorbs WP1.6 data model).

Sources, strongest first (the winner decides, weaker ones are only noted when they disagree):

1. ``STATIC``     closinfo of a closure block in the data section (exact).
2. ``HEAP``       closinfo stored by an inline closure allocation in code (exact).
3. ``ENTRY``      ``camlX.entry`` is called without arguments by ``caml_program``.
4. ``CALLSITE``   argument registers set before direct calls (a lower bound per site; the
                  maximum over the sites is used).
5. ``FRAMETABLE`` reserved for WP4.5 (debuginfo / live-slot facts): :func:`decide` accepts it,
                  nothing produces it yet.

The user's own choice (the "Fix OCaml calling convention" action) is never decided here: it is
recorded in the prototype store and wins by not being overwritten.

Pure: no ``ida_*``. Ref: ABI doc sections 2 and 4.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class Source(StrEnum):
    STATIC = "static"
    HEAP = "heap"
    ENTRY = "entry"
    CALLSITE = "callsite"
    FRAMETABLE = "frametable"
    USER = "user"  # only used as a label in the prototype store


# strongest first
_PRIORITY = (Source.STATIC, Source.HEAP, Source.ENTRY, Source.FRAMETABLE, Source.CALLSITE)


@dataclass(frozen=True, slots=True)
class Evidence:
    """One observation about a function: ``arity`` value params, env param when ``has_env``.

    ``arity`` is signed as in closinfo (negative = tupled; the full-application entry takes
    ``|arity|`` arguments). ``count`` counts identical observations (e.g. call sites).
    """

    source: Source
    arity: int
    has_env: bool = False
    count: int = 1


@dataclass(frozen=True, slots=True)
class Decision:
    arity: int
    has_env: bool
    source: Source
    confidence: str  # "high" | "medium" | "low"
    notes: tuple[str, ...] = ()


def decide(evidence: Iterable[Evidence]) -> Decision | None:
    """Pick the arity of one function, or ``None`` when there is nothing reliable.

    * ``STATIC``/``HEAP``: all observations must agree on the arity (else ``None`` + conflict
      is impossible to resolve safely); ``has_env`` is true when any of them says so.
    * ``CALLSITE``: ``arity`` = maximum over the sites; confidence ``medium`` when at least
      two sites reach it, otherwise ``low``. A maximum of 0 is "nothing visible": ``None``.
    Disagreements with weaker sources are listed in ``notes``.
    """
    by_source: dict[Source, list[Evidence]] = {}
    for ev in evidence:
        by_source.setdefault(ev.source, []).append(ev)
    decision: Decision | None = None
    notes: list[str] = []
    for src in _PRIORITY:
        evs = by_source.get(src)
        if not evs:
            continue
        cand = _decide_one(src, evs)
        if cand is None:
            notes.append(f"{src.value}: ambiguous ({_fmt(evs)})")
            continue
        if decision is None:
            decision = cand
        elif (cand.arity, cand.has_env) != (decision.arity, decision.has_env):
            notes.append(
                f"{src.value} says {_slots(cand)} slots, {decision.source.value} decided {_slots(decision)}"
            )
    if decision is None:
        return None
    return Decision(decision.arity, decision.has_env, decision.source, decision.confidence, tuple(notes))


def _slots(d: Decision) -> int:
    return abs(d.arity) + (1 if d.has_env else 0)


def _fmt(evs: Sequence[Evidence]) -> str:
    return ", ".join(sorted({f"{e.arity}{'+env' if e.has_env else ''}" for e in evs}))


def _decide_one(src: Source, evs: Sequence[Evidence]) -> Decision | None:
    if src in (Source.STATIC, Source.HEAP, Source.FRAMETABLE, Source.ENTRY):
        arities = {e.arity for e in evs}
        if len(arities) != 1:
            return None
        return Decision(arities.pop(), any(e.has_env for e in evs), src, "high")
    # CALLSITE: lower bounds, maximum wins
    best = max(abs(e.arity) for e in evs)
    if best == 0:
        return None
    reaching = sum(e.count for e in evs if abs(e.arity) == best)
    return Decision(best, False, src, "medium" if reaching >= 2 else "low")


# ---------------------------------------------------------------------------------------------
# WP1.6: closure map  code address -> function entry of a closure block
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClosureEntry:
    """What a closure block says about one function (``ClosureFn`` of the WP1.6 spec).

    ``block_ea`` is the static block (field 0, header at ``block_ea - 8``) for ``kind ==
    "static"``, or the address of the instruction storing the header for ``kind == "heap"``.
    """

    arity: int  # signed closinfo arity
    has_env: bool
    block_ea: int
    kind: str  # "static" | "heap"

    def to_json(self) -> list[Any]:
        return [self.arity, self.has_env, self.block_ea, self.kind]

    @classmethod
    def from_json(cls, v: Sequence[Any]) -> ClosureEntry:
        return cls(int(v[0]), bool(v[1]), int(v[2]), str(v[3]))


CLOSURE_MAP_VERSION = 1


def closure_map_to_json(cmap: Mapping[int, ClosureEntry]) -> dict[str, Any]:
    return {
        "version": CLOSURE_MAP_VERSION,
        "entries": {f"{ea:x}": e.to_json() for ea, e in sorted(cmap.items())},
    }


def closure_map_from_json(d: Mapping[str, Any] | None) -> dict[int, ClosureEntry]:
    if not d or d.get("version") != CLOSURE_MAP_VERSION:
        return {}
    return {int(k, 16): ClosureEntry.from_json(v) for k, v in d.get("entries", {}).items()}


def merge_closure_entries(
    items: Iterable[tuple[int, ClosureEntry]],
) -> tuple[dict[int, ClosureEntry], set[int]]:
    """Fold observations ``(code ea, entry)`` into one map; static beats heap.

    Returns ``(map, conflicts)``: ``conflicts`` are code addresses where observations of the
    same kind disagree on the arity (the first observation is kept, callers should not trust it).
    """
    out: dict[int, ClosureEntry] = {}
    conflicts: set[int] = set()
    for ea, e in items:
        cur = out.get(ea)
        if cur is None:
            out[ea] = e
            continue
        if cur.kind == e.kind:
            if cur.arity != e.arity:
                conflicts.add(ea)
            elif e.has_env and not cur.has_env:
                out[ea] = ClosureEntry(cur.arity, True, cur.block_ea, cur.kind)
        elif e.kind == "static":
            out[ea] = e
    return out, conflicts


def arity_histogram(decisions: Iterable[Decision]) -> Counter[str]:
    return Counter(f"{d.source.value}/{d.confidence}" for d in decisions)
