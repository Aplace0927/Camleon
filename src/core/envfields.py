"""Names for the fields of closure environments (Phase 2 / S7, pure).

``fun x -> x + n`` is compiled to a closure block ``[code, closinfo, n]``; the code receives the
block as ``env`` and reads ``n`` as ``*(env + 16)``. The name ``n`` is not in the binary, but where
the word is *stored* is: the creating function stores one of its own parameters, another closure,
a module field... :mod:`src.core.envflow` finds those origins; this module turns an origin into a
field name and picks one name per word when a closure is created at several places.

Naming rules (deterministic, ASCII identifiers, see :func:`sanitize`):

================================  ====================================  ====================
what is stored                    field name                            example
================================  ====================================  ====================
parameter ``i`` of the creator    ``<creator>_a<i>``                    ``make_adder_a0``
a closure (code known)            ``f_<code label>``                    ``f_add_274``
a module field                    the field name                        ``add3``
a result of calling ``g``         ``<g>_ret``                           ``make_adder_ret``
a word of the creator's env       the name of that word there           (chain)
a constant OCaml int ``k``        ``int_<k>`` (``int_m5`` for -5)       ``int_10``
anything else                     ``env<j>`` (``j`` = index)            ``env2``
================================  ====================================  ====================

Labels are the function name; the stamp is kept only for anonymous functions (``fun_636``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence

from src.core import cnames
from src.core.infer import ClosureShape, fn_offsets
from src.core.mangling import SymKind, parse_symbol

# member names the closure block itself uses (closure.closure_struct_fields): never reused
RESERVED = frozenset({"code", "closinfo", "full_app", "infix"})
_RESERVED_RE = re.compile(r"^(code|closinfo|full_app|infix)\d*$")
_BAD = re.compile(r"[^0-9A-Za-z_]")
_ANON = frozenset({"fun", "anon_fn", "function"})


def sanitize(name: str, fallback: str = "x") -> str:
    """A C identifier: bad characters become ``_``, never empty, never starting with a digit."""
    s = _BAD.sub("_", name).strip("_") or fallback
    s = re.sub(r"_+", "_", s)
    return f"_{s}" if s[0].isdigit() else s


def label(raw: str, prefer_sep: str | None = None) -> str:
    """Short, readable label of a function symbol: ``camlA.make_adder_288`` -> ``make_adder``,
    ``camlA.fun_474`` -> ``fun_474`` (anonymous functions keep the stamp), unparsable names are
    sanitised as they are (``sub_4A1B20`` stays)."""
    sym = parse_symbol(raw, prefer_sep)
    if sym.kind in (SymKind.FUNCTION, SymKind.FLAMBDA_CLOSURE) and sym.name:
        if sym.name in _ANON and sym.stamp is not None:
            return sanitize(f"{sym.name}_{sym.stamp}")
        return sanitize(sym.name)
    return sanitize(raw.removeprefix("caml"))


def struct_label(raw: str, prefer_sep: str | None = None) -> str:
    """Label that is unique inside a unit: name and stamp (``make_adder_288``)."""
    sym = parse_symbol(raw, prefer_sep)
    if sym.kind in (SymKind.FUNCTION, SymKind.FLAMBDA_CLOSURE) and sym.name:
        return sanitize(f"{sym.name}_{sym.stamp}" if sym.stamp is not None else sym.name)
    return sanitize(raw.removeprefix("caml"))


def unit_of(raw: str, prefer_sep: str | None = None) -> str:
    sym = parse_symbol(raw, prefer_sep)
    return sanitize(sym.unit) if sym.unit else ""


def data_label(raw: str, prefer_sep: str | None = None) -> str:
    """Label of a data symbol, typically a module field: ``camlA.add3`` -> ``add3``."""
    sym = parse_symbol(raw, prefer_sep)
    if sym.name:
        return sanitize(sym.name)
    return sanitize(raw.removeprefix("caml"))


# --------------------------------------------------------------------------- field names


def param_name(creator_label: str, index: int) -> str:
    return sanitize(f"{creator_label}_a{index}")


def closure_name(code_label: str) -> str:
    return sanitize(f"f_{code_label}")


def call_name(callee_label: str) -> str:
    return sanitize(f"{callee_label}_ret")


def int_name(tagged: int) -> str | None:
    """Name for a constant stored in the environment; ``None`` if it is not a tagged int."""
    if tagged & 1 == 0:
        return None
    v = (tagged - (1 << 64) if tagged >> 63 else tagged) >> 1
    return f"int_{v}" if v >= 0 else f"int_m{-v}"


def generic_name(index: int) -> str:
    return f"env{index}"


def is_generic(name: str) -> bool:
    return re.fullmatch(r"env\d+", name) is not None


def choose_name(candidates: Iterable[str | None], index: int) -> str:
    """One name for a word created at several sites: the common name, else ``env<index>``.

    ``None`` candidates (origin unknown at that site) do not veto a name the other sites agree on.
    """
    known = {c for c in candidates if c}
    if len(known) == 1:
        return known.pop()
    return generic_name(index)


def unique_names(names: Sequence[str], taken: Iterable[str] = ()) -> list[str]:
    """Make the names distinct (``x``, ``x_2``, ``x_3``) and different from ``taken`` and from the
    block's own member names; the first occurrence keeps its name. Names IDA's parser rejects
    (``new``, ``class``...: :mod:`src.core.cnames`) get a ``_`` suffix."""
    used = set(taken)
    out: list[str] = []
    for i, n in enumerate(names):
        base = cnames.safe_name(n) if not _RESERVED_RE.match(n) else generic_name(i)
        cand, k = base, 1
        while cand in used or _RESERVED_RE.match(cand):
            k += 1
            cand = f"{base}_{k}"
        used.add(cand)
        out.append(cand)
    return out


def env_struct_name(label_: str, unit: str | None = None) -> str:
    """``Env_<label>``; ``Env_<Unit>_<label>`` when the label alone is ambiguous."""
    return f"Env_{unit}_{label_}" if unit else f"Env_{label_}"


def find_collisions(
    raw_names: Iterable[tuple[int, str]],
    prefer_sep: str | None = None,
    preferred: Callable[[int], bool] | None = None,
) -> set[int]:
    """Entries (``ea``) whose :func:`struct_label` is shared with another function: they get the
    unit in their struct name.

    ``preferred(ea)`` (user code, as opposed to the Stdlib) keeps the short name when it is the
    only preferred entry of its label, so analysing more Stdlib closures never renames a user
    struct."""
    by_label: dict[str, list[int]] = {}
    for ea, raw in raw_names:
        by_label.setdefault(struct_label(raw, prefer_sep), []).append(ea)
    out: set[int] = set()
    for eas in by_label.values():
        if len(eas) < 2:
            continue
        keep = [ea for ea in eas if preferred(ea)] if preferred is not None else []
        out.update(ea for ea in eas if not (len(keep) == 1 and ea == keep[0]))
    return out


# --------------------------------------------------------------------------- layout


def member_decls(
    shape: ClosureShape,
    k: int,
    env: Sequence[tuple[str, str]],
    sibling_labels: Sequence[str],
    *,
    closinfo_type: str,
    header_type: str,
) -> list[str] | None:
    """Member declarations (``"type name"``) of the struct seen through the ``env`` pointer of
    function ``k`` of a closure block: everything from its code word to the end of the block.

    ``env`` lists ``(c type, name)`` of the environment words, ``sibling_labels[i]`` names the
    function ``i`` of the block (used for the other functions of an infix set, ``code_od``).
    The offsets are the ones of ``src.core.infer.env_block`` / the data-section structs by
    construction: ``code`` / ``closinfo`` / ``full_app`` words, an infix header before every
    function but the first, then the environment. ``None`` when the shape is inconsistent.
    """
    offs = fn_offsets(shape)
    if offs is None or not 0 <= k < len(shape.arities):
        return None
    last = len(shape.arities) - 1
    env_words = shape.wosize - (offs[last] + (2 if shape.arities[last] == 1 else 3))
    if len(env) != env_words:
        return None
    out: list[str] = []
    for i in range(k, len(shape.arities)):
        sfx = "" if i == k else f"_{sibling_labels[i]}"
        if i > k:
            out.append(f"{header_type} infix{sfx}")
        out.append(f"void *code{sfx}")
        out.append(f"{closinfo_type} closinfo{sfx}")
        if shape.arities[i] != 1:
            out.append(f"void *full_app{sfx}")
    for ctype, name in env:
        out.append(f"{ctype}{name}" if ctype.endswith("*") else f"{ctype} {name}")
    return out


__all__ = [
    "RESERVED", "call_name", "choose_name", "closure_name", "data_label", "env_struct_name",
    "find_collisions", "generic_name", "int_name", "is_generic", "label", "member_decls", "param_name",
    "sanitize", "struct_label", "unique_names", "unit_of",
]  # fmt: skip
