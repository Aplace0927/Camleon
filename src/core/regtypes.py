"""Pure helpers for typing/naming the ``r14`` / ``r15`` register variables (WP2.3).

ocamlopt keeps ``Caml_state`` in r14 and the minor-heap allocation pointer in r15 for the whole
function (ABI doc section 2). Hex-Rays shows them as plain locals (``_QWORD *v1; // r14``); the
IDA module gives them a type and a name so ``*(_QWORD *)(v1 + 40)`` reads
``Caml_state->current_stack``. This module only decides *names*; it never touches the IDB.

Ref: asmcomp/amd64/proc.ml (r14 = domain state, r15 = young_ptr), runtime/amd64.S.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.core import abi


@dataclass(frozen=True, slots=True)
class RegSpec:
    """One pinned OCaml register: IDA register name, lvar base name, C type declaration."""

    reg: str
    base_name: str
    type_decl: str


# Type names reference ``caml_domain_state`` / ``value`` registered by config/types.toml.
CAML_STATE = RegSpec(abi.DOMAIN_STATE_REG, "Caml_state", "caml_domain_state *")
YOUNG_PTR = RegSpec(abi.ALLOC_PTR_REG, "young_ptr", "value *")
SPECS: tuple[RegSpec, ...] = (CAML_STATE, YOUNG_PTR)


def candidate_name(base: str, index: int) -> str:
    """``base`` for index 0, then ``base_1``, ``base_2`` ... (several lvars in one register)."""
    return base if index == 0 else f"{base}_{index}"


def is_generated_name(base: str, name: str) -> bool:
    """True if ``name`` is one of the names :func:`candidate_name` produces for ``base``."""
    return re.fullmatch(rf"{re.escape(base)}(_\d+)?", name) is not None


def plan_names(base: str, lvars: list[tuple[str, bool]], taken: set[str]) -> list[str | None]:
    """Decide the name of each lvar living in one register.

    ``lvars`` is ``[(current_name, user_named)]`` in a stable order; ``taken`` holds the names of
    all *other* lvars of the function. Result per lvar: the name to set, or ``None`` to leave it
    alone (a hand-given user name, never overwritten). A lvar that already carries one of our
    generated names keeps it, so reapplying is a no-op.
    """
    used = set(taken)
    out: list[str | None] = [None] * len(lvars)
    hand_named = [user and not is_generated_name(base, name) for name, user in lvars]
    for (name, _user), hand in zip(lvars, hand_named):
        if hand:
            used.add(name)
    for i, (name, _user) in enumerate(lvars):
        if not hand_named[i] and is_generated_name(base, name) and name not in used:
            out[i] = name
            used.add(name)
    for i in range(len(lvars)):
        if out[i] is not None or hand_named[i]:
            continue
        k = 0
        while candidate_name(base, k) in used:
            k += 1
        out[i] = candidate_name(base, k)
        used.add(out[i])
    return out
