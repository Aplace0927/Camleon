"""Pure model of ``match s with "foo" -> ..`` as ocamlopt compiles it (Phase 2 / S3b).

``asmcomp/strmatch.ml`` turns the string patterns into a decision tree over the *words* of the
string block: a switch on ``Wosize_val(s)`` and / or on word 0, then ``cell == K`` (first
patterns of three or fewer) or a binary search ``cell < K`` on 64-bit constants, one level per
word. A constant ``K`` is an exact pattern word (``pat_of_string``): the string's bytes in
little-endian order; the *last* word (index ``len / 8``) carries the padding of the string block
(``runtime/str.c`` ``caml_string_length``): bytes after the text are zero and the last byte of the
block is ``8 * wosize - 1 - len``, so for the last word ``K >> 56`` is in ``0 .. 7`` and the text
length inside it is ``7 - (K >> 56)``. Every earlier word is 8 text bytes (no padding).

This module decodes such constants (no decompiler types): :func:`classify` says whether a 64-bit
constant is a plausible *string word* (and what text it holds), :func:`assemble` joins the words of
one path of the tree into the whole string, :func:`literal` renders bytes as a C-like literal.
Whether a given constant in a given function is really a string word depends on evidence the
adapter collects (the compared expression is a ``Field`` of a value that is size-checked, several
constants of the same value, ...): that policy lives in ``src/modules/hexrays_strconst.py``; this
module only answers "could these bytes be text".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from src.core import abi

WORD_BITS = abi.WORD_SIZE * 8
WORD_MASK = (1 << WORD_BITS) - 1
MAX_PAD = abi.WORD_SIZE - 1  # strmatch.ml pat_of_string: last byte = n*size_addr - 1 - len, in 0 .. 7
_TEXT_CTRL = frozenset((0x09, 0x0A, 0x0D))  # tab, newline, carriage return: the control characters kept


@dataclass(frozen=True, slots=True)
class Word:
    """A 64-bit constant seen as a word of a string block."""

    kind: str  # "last" (holds the padding byte: the string ends in this word) or "full" (8 text bytes)
    data: bytes  # the text bytes of this word (``8`` for full, ``7 - pad`` for last), no padding
    pad: int | None  # the padding byte of a "last" word

    @property
    def text_len(self) -> int:
        return len(self.data)


def _ascii_text(b: int) -> bool:
    return 0x20 <= b <= 0x7E or b in _TEXT_CTRL


def _utf8_len(lead: int) -> int:
    """Length of the sequence a lead byte starts (0: not a lead byte). Ref: RFC 3629."""
    if 0xC2 <= lead <= 0xDF:
        return 2
    if 0xE0 <= lead <= 0xEF:
        return 3
    if 0xF0 <= lead <= 0xF4:
        return 4
    return 0


def text_ok(data: bytes, head_cut: bool = False, tail_cut: bool = False) -> bool:
    """``data`` is text: printable ASCII (plus tab / newline / return) and valid UTF-8.

    ``head_cut`` / ``tail_cut``: the bytes may start / end inside a multi-byte character, which then
    continues in the neighbouring word (an emoji split across the 8-byte boundary).
    """
    i, n = 0, len(data)
    if head_cut:
        while i < n and i < 3 and 0x80 <= data[i] <= 0xBF:
            i += 1
    end = n
    if tail_cut:
        for back in range(1, min(3, n - i) + 1):  # an incomplete sequence at the end: lead + continuations
            lead = data[n - back]
            if _utf8_len(lead) > back and all(0x80 <= c <= 0xBF for c in data[n - back + 1:]):
                end = n - back
                break
    core = data[i:end]
    for b in core:
        if b >= 0x80:
            break
        if not _ascii_text(b):
            return False
    else:
        return True
    try:
        core.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return all(_ascii_text(b) or b >= 0x80 for b in core)


def classify(value: int, index: int | None = None) -> Word | None:
    """The string word ``value`` could be, or None.

    ``index``: position of the word in the string when known (0: the string starts here, so no
    character continues from a previous word); None: any position.
    A *last* word needs ``K >> 56 <= 7``, zero bytes between the text and the padding byte and
    text bytes that are printable / valid UTF-8; a *full* word needs 8 text bytes (a byte below
    0x20 other than tab / newline / return, or a NUL, is not text). Plain integers pass only by
    accident (about 2^-11 for a random 64-bit value); the adapter adds evidence on top.
    """
    value &= WORD_MASK
    head_cut = index != 0
    top = value >> (WORD_BITS - 8)
    if top <= MAX_PAD:
        length = MAX_PAD - top
        raw = value.to_bytes(abi.WORD_SIZE, "little")
        if any(raw[length:MAX_PAD]):  # bytes between the text and the padding byte are zero
            return None
        data = raw[:length]
        if text_ok(data, head_cut, False):
            return Word("last", data, top)
        return None
    data = value.to_bytes(abi.WORD_SIZE, "little")
    if text_ok(data, head_cut, True) and all(b != 0 for b in data):
        return Word("full", data, None)
    return None


def assemble(words: Sequence[int]) -> bytes | None:
    """The string whose words are ``words`` (``len(string) // 8 + 1`` of them), None when they are not one.

    Every word but the last must be a full word, the last one a last word; the text must be valid UTF-8
    as a whole (or plain bytes when it holds no byte >= 0x80)."""
    if not words:
        return None
    out = bytearray()
    for i, w in enumerate(words):
        info = classify(w, i)
        want = "last" if i == len(words) - 1 else "full"
        if info is None or info.kind != want:
            return None
        out += info.data
    data = bytes(out)
    return data if text_ok(data) else None


def literal(data: bytes) -> str:
    """A double-quoted literal: UTF-8 text as is, other bytes ``\\xNN``, ``"`` and ``\\`` escaped."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is not None:
        return '"' + "".join(_escape_char(ch) for ch in text) + '"'
    return '"' + "".join(_escape_char(chr(b)) if b < 0x80 else f"\\x{b:02X}" for b in data) + '"'


def _escape_char(ch: str) -> str:
    if ch in '"\\':
        return "\\" + ch
    if ch == "\n":
        return "\\n"
    if ch == "\t":
        return "\\t"
    if ch == "\r":
        return "\\r"
    if ch < " " or ch == "\x7f":
        return f"\\x{ord(ch):02X}"
    return ch


def _pieces(data: bytes) -> list[tuple[str, bool]]:
    """``(text, is_raw_byte)`` per character; a byte that is not part of a whole character is raw."""
    out: list[tuple[str, bool]] = []
    i, n = 0, len(data)
    while i < n:
        b = data[i]
        k = 1 if b < 0x80 else _utf8_len(b)
        if k and i + k <= n:
            try:
                out.append((data[i:i + k].decode("utf-8"), False))
                i += k
                continue
            except UnicodeDecodeError:
                pass
        out.append((f"\\x{b:02X}", True))
        i += 1
    return out


def fragment(data: bytes) -> str:
    """One word's text as a literal: UTF-8 as is, bytes of a character continued in the neighbouring word ``\\xNN``."""
    return '"' + "".join(t if raw else _escape_char(t) for t, raw in _pieces(data)) + '"'


def fragment_text(data: bytes) -> str:
    """:func:`fragment` without quotes or escapes, for a string node of the ctree (Hex-Rays escapes it itself)."""
    return "".join(t for t, _ in _pieces(data))


# --- evidence helpers (shared by the adapter and the tests) -------------------------------------------------
def distinct_plausible(constants: Sequence[int]) -> int:
    """How many different constants of ``constants`` are plausible string words."""
    return len({c & WORD_MASK for c in constants if classify(c) is not None})


def summary(strings: Sequence[bytes], limit: int = 6) -> str:
    """``"a", "b", ...`` for the match comment; at most ``limit`` literals, then ``+N more``."""
    shown = [literal(s) for s in strings[:limit]]
    if len(strings) > limit:
        shown.append(f"+{len(strings) - limit} more")
    return ", ".join(shown)


def case_pieces(
    strings: Sequence[bytes],
    results: Mapping[bytes, str] | None = None,
    default: str | None = None,
    limit: int = 24,
) -> list[str]:
    """The listed cases of a string match: ``"go" -> 1``, ..., ``+N more``, ``_ -> 0``.

    ``results`` maps a string to the text of what its case returns (``...`` when the leaf is not a simple
    value); they are shown only when *every* string has one and at least one is known, otherwise the plain
    literals are listed.
    ``default`` is the result of the cases no string takes."""
    full = (bool(strings) and results is not None and all(s in results for s in strings)
            and any(results[s] != "..." for s in strings))  # nothing known: plain literals
    pieces = [literal(s) + (f" -> {results[s]}" if full else "") for s in strings[:limit]]
    if len(strings) > limit:
        pieces.append(f"+{len(strings) - limit} more")
    if full and default is not None:
        pieces.append(f"_ -> {default}")
    return pieces
