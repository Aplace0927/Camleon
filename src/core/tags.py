"""Block tags as an enum, and closinfo words as ``CLOSINFO(arity, startenv)`` (Phase 2 / S8).

Pure (no ``ida_*``). The numbers live in :mod:`src.core.abi` (``TAG_C_NAMES``) and the closinfo
layout in :mod:`src.core.closinfo`; this module only decides *which* constants are tags or
closure-info words and how they are spelled. Ref: runtime/caml/mlvalues.h.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.core import abi
from src.core.closinfo import Closinfo, decode_closinfo
from src.core.errors import CamleonAnalysisError

# Below this the tag is a constructor index ("variant tag"), not one of the runtime's special tags.
FIRST_SPECIAL_TAG = min(v for _, v in abi.TAG_C_NAMES)
# Closure start-environment sanity bound (words from the code pointer to the first environment
# slot; real closures have 2 or 3, plus the infix pairs of mutually recursive functions).
MAX_STARTENV = 1 << 10


def tag_members(version: tuple[int, int, int] | None = None) -> tuple[tuple[str, int], ...]:
    """``(C name, value)`` of the runtime tags for an OCaml version (identical in 5.0 .. 5.5)."""
    return abi.TAG_C_NAMES


def is_special_tag(value: int) -> bool:
    """True for the values the enum names (``Forcing_tag`` .. ``Custom_tag``)."""
    return FIRST_SPECIAL_TAG <= value <= 255


def enum_serial(value: int, relational: bool = False, version: tuple[int, int, int] | None = None) -> int:
    """Index of the member to show among those sharing ``value`` (IDA enum *serial*).

    251 is ``Abstract_tag`` and ``No_scan_tag``: the second spelling reads right in a range test
    (``Tag_val(x) < No_scan_tag``), the first in an equality or an allocation.
    """
    same = [n for n, v in tag_members(version) if v == value]
    if len(same) < 2:
        return 0
    want = "No_scan_tag" if relational else "Abstract_tag"
    return same.index(want) if want in same else 0


def tag_name(value: int, relational: bool = False) -> str | None:
    """C name of the tag constant ``value`` (None when it is not a special tag)."""
    same = [n for n, v in tag_members() if v == value]
    return same[enum_serial(value, relational)] if same else None


def allocator_tag_arg(callee: str) -> int | None:
    """Index of the tag argument of the runtime allocator ``callee`` (None: not an allocator)."""
    return abi.TAG_ALLOCATORS.get(callee)


# --- closure info -----------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ClosinfoView:
    arity: int  # signed, negative = tupled
    startenv: int


def as_closinfo(value: int) -> ClosinfoView | None:
    """Decode ``value`` when it can be a closure info word: bit 0 set, an arity that is not zero
    (0 would be an ordinary tagged int) and a plausible start-of-environment offset."""
    value &= abi.WORD_MASK
    try:
        ci: Closinfo = decode_closinfo(value)
    except CamleonAnalysisError:
        return None
    if ci.arity in (0, -1) or not 2 <= ci.startenv <= MAX_STARTENV:
        return None  # tupled arity is -n with n >= 2 (-1 is never produced)
    return ClosinfoView(ci.arity, ci.startenv)


def closinfo_text(value: int) -> str | None:
    """``CLOSINFO(arity, startenv)`` for a closinfo word, else None."""
    ci = as_closinfo(value)
    return None if ci is None else f"CLOSINFO({ci.arity}, {ci.startenv})"
