"""Who owns a pseudocode comment: Camleon or the user (Phase 2 / N14). Pure, no ``ida_*``.

Camleon's Hex-Rays views put comments into ``cfunc.user_cmts``; the decompiler saves that whole
map when the user comments anything, so our generated texts leak into the database. We record what
we generated per function (``Record``: ``(ea, itp) -> text``) and decide by exact text:

* a stored comment at ``(ea, itp)`` is **ours** iff the record has that location with the *same*
  text (the user editing our comment makes it theirs);
* functions without any record (databases written before N14) fall back to the exact *shape* of
  the texts the views generate (``legacy_shape``), anchored, so free-form user text is not matched.
"""

from __future__ import annotations

import json
import re

Key = tuple[int, int]  # (ea, itp): the treeloc of the comment
Record = dict[Key, str]

# every line a view generates (src/core/match.py format_summary / format_record / case_text,
# hexrays_exn coverage comments, hexrays_closure callee notes)
_LINE_SHAPES = tuple(
    re.compile(p)
    for p in (
        r"match [^:]+: (?:constant ctors?(?: \{[^{}]*\})?|blocks\b[^;]*)(?:; blocks\b[^;]*)?",
        r"record [^:]+: block of >= \d+ fields \(reads \d+(?:, \d+)*\)",
        r"constant ctor -?\d+",
        r"block tag \d+(?:, arity \d+)?",
        r"try \d+(?: \(inside try \d+\))?(?:: handler runs when \S+ != 0(?:; protects: .+)?)?",
        r"-> [^\s,]+(?:, [^\s,]+)*",
    )
)


def legacy_shape(text: str) -> bool:
    """Does every line of ``text`` have the exact shape of a Camleon-generated comment line?"""
    lines = text.split("\n")
    return bool(text) and all(any(p.fullmatch(ln) for p in _LINE_SHAPES) for ln in lines)


def is_ours(record: Record | None, key: Key, text: str) -> bool:
    """Is the stored comment ``text`` at ``key`` one we generated?

    ``record`` is ``None`` for a function that never had one (legacy database): shape fallback.
    """
    if record is None:
        return legacy_shape(text)
    return record.get(key) == text


def encode(record: Record) -> bytes:
    rows = [[ea, itp, text] for (ea, itp), text in sorted(record.items())]
    return json.dumps({"v": 1, "c": rows}, separators=(",", ":")).encode("utf-8")


def decode(raw: bytes | None) -> Record | None:
    """The record stored for a function, ``None`` when there is none (or it is unreadable)."""
    if not raw:
        return None
    try:
        d = json.loads(bytes(raw).decode("utf-8"))
        return {(int(ea), int(itp)): str(text) for ea, itp, text in d["c"]}
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return None
