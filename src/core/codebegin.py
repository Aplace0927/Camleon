"""Recover the real name of a function hidden behind a unit-boundary symbol (pure, no IDA).

``camlFoo.code_begin`` (and the previous unit's ``camlBar.code_end``, and the startup unit's
``caml_startup.code_begin``) are emitted at the address of the first function of the unit when
no alignment padding separates them (asmcomp/amd64/emit.mlp ``begin_assembly`` /
``end_assembly``: ``.text; .globl code_begin; code_begin:`` then the functions). IDA keeps one
name per address, so the function shows up as ``camlFoo.code_begin`` and its own symbol
(``camlFoo.add_274``) is lost, although the ELF ``.dynsym`` still has both (see
:mod:`src.core.elfsyms`). Sources of the real name, best first:

1. an alias at the same address in ``.dynsym`` (exact, with stamp);
2. the ``defname`` of the call sites of the function in the frametable debuginfo
   (``Foo.add``: the binding name, no stamp).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from src.core.abi import Profile
from src.core.mangling import SymKind, format_symbol, parse_symbol

# name of the startup function (cmm_helpers.ml entry_point of the "_startup" unit)
CAML_PROGRAM = "caml_program"
_STARTUP_BOUNDARY = frozenset(
    {
        "caml_startup.code_begin",
        "caml_startup__code_begin",
        "caml_startup.code_end",
        "caml_startup__code_end",
    }
)
_BOUNDARY_TAILS = frozenset({"code_begin", "code_end"})
_BINDING = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")


def is_boundary_name(name: str, profile: Profile | None = None) -> bool:
    """``camlFoo.code_begin`` / ``camlFoo.code_end`` / ``caml_startup.code_begin`` (any separator)."""
    if name in _STARTUP_BOUNDARY:
        return True
    sym = parse_symbol(name, prefer_sep=profile.symbol_sep if profile else None)
    return sym.kind is SymKind.UNIT_SPECIAL and sym.name in _BOUNDARY_TAILS


def function_candidates(names: Iterable[str], profile: Profile | None = None) -> list[str]:
    """Names among ``names`` that can be the function symbol: stamped functions, ``caml_program``."""
    out: list[str] = []
    for n in names:
        if n in out:
            continue
        if n == CAML_PROGRAM:
            out.append(n)
            continue
        sym = parse_symbol(n, prefer_sep=profile.symbol_sep if profile else None)
        if sym.kind is SymKind.FUNCTION and sym.unit and sym.stamp is not None:
            out.append(n)
    return out


def resolve_alias(
    current: str, aliases: Sequence[str], profile: Profile | None = None
) -> str | None:
    """Real function name for a function currently named ``current`` (a boundary symbol).

    ``aliases``: the other names exported at the same address. ``None`` when ``current`` is not a
    boundary name, when no alias is a function symbol, or when it is ambiguous (two functions
    cannot share an address, so ambiguity means a symbol table we do not understand).
    """
    if not is_boundary_name(current, profile):
        return None
    cands = function_candidates(aliases, profile)
    return cands[0] if len(cands) == 1 else None


def binding_from_defname(unit: str, defname: str) -> str | None:
    """``S02_closures.add`` -> ``add`` for a top-level binding of ``unit`` (else ``None``).

    Frametable ``defname`` is ``Unit.path`` (backtrace_nat.c / ``Debuginfo.item``); anonymous
    functions end in ``(fun)`` and nested bindings have more dots, neither names a function.
    """
    head = f"{unit}."
    if not defname.startswith(head):
        return None
    tail = defname[len(head) :]
    return tail if _BINDING.match(tail) and tail != "fun" else None


def name_from_defnames(unit: str, defnames: Iterable[str | None], profile: Profile) -> str | None:
    """Symbol-shaped name (``camlFoo.add``, stamp unknown) if the call sites agree on one binding.

    ``None`` with the ``__`` separator (5.0): ``camlFoo__add`` without a stamp would parse as the
    module block of a unit ``Foo__add`` (``mangling.parse_symbol``).
    """
    if profile.symbol_sep != ".":
        return None
    found = {b for d in defnames if d and (b := binding_from_defname(unit, d))}
    if len(found) != 1:
        return None
    return format_symbol(unit, found.pop(), None, profile)
