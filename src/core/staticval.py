"""Static OCaml values as source-like text (Phase 2 / S9). Pure: no ``ida_*`` (contract C1).

A static block in the data section is a tree of words (immediates, pointers to more static blocks).
:func:`render_static` prints that tree the way the value would be written in OCaml::

    [1; 2; 3]    ["alpha"; "beta"]    [["a"; "b"]; ["c"]; []]    (1, "x")    Some 42
    [|1.; 2.; 3.5|]    0x1122334455667788L    <fun camlFoo.f_12>    #2(7, "seven")

What the binary does *not* record is the type, so the shape is a reading of the layout (rules below);
the numbers and strings are exact:

* tag 0, two fields, second field ``1`` or another such cell, chain ending in ``1``: a **list**
  (``[a; b; c]``); a pair whose second component happens to look the same reads as a list too.
* tag 0, one field: ``Some x`` (also ``Ok x``, ``Left x``, any first constructor with one argument).
* tag 0, several fields: ``(a, b, c)`` (tuple, record, array of values: one layout).
* tag k > 0: ``#k(a, b)`` (the k-th non-constant constructor of some variant).
* immediates: the integer (``Val_int``); ``1`` is also ``false`` / ``()`` / ``[]`` / ``None``, so it is
  written ``0``; inside a list that also holds lists an immediate 1 is ``[]``.
* strings ``"..."``, floats ``3.14``, float arrays ``[|..|]``, ``Int32`` / ``Int64`` / ``Nativeint``
  as ``0x...l`` / ``0x...L`` / ``0x...n``, closures ``<fun name>``, exception constructors
  ``<exn "Unit.Name">``, other custom blocks ``<custom ops_name>``.

Depth, element count, node count and total length are limited (``Limits``): the rest is ``...``.
Never raises on malformed memory (a word that is not a static block prints as a symbol or ``0xADDR``).
Ref: runtime/caml/mlvalues.h (tags, ``Val_int``), runtime/ints.c (custom ops names), ABI doc 3 and 5.
"""

from __future__ import annotations

import struct
from collections.abc import Mapping
from dataclasses import dataclass

from src.core import abi
from src.core.errors import CamleonAnalysisError
from src.core.header import Header, decode_header
from src.core.memory import MemoryReader, signed

_NO_NAME = ""


@dataclass(frozen=True, slots=True)
class Limits:
    depth: int = 5  # nesting levels printed
    items: int = 12  # list elements / tuple fields / array cells printed
    nodes: int = 64  # blocks printed in all
    strlen: int = 32  # characters of a string
    chars: int = 240  # the whole text


DEFAULT_LIMITS = Limits()


def _escape(data: bytes, limit: int) -> str:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    out: list[str] = []
    for ch in text[:limit]:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif o < 0x20 or o == 0x7F:
            out.append(f"\\x{o:02X}")
        else:
            out.append(ch)
    more = "..." if len(text) > limit else ""
    return f'"{"".join(out)}{more}"'


def float_text(v: float) -> str:
    """OCaml-style float: ``1.``, ``0.5``, ``3.14``, ``nan``, ``inf``."""
    if v != v:
        return "nan"
    if v in (float("inf"), float("-inf")):
        return "inf" if v > 0 else "-inf"
    s = f"{v:.12g}"
    if "e" not in s and "." not in s:
        s += "."
    return s


def int_text(v: int, suffix: str) -> str:
    """``5L`` for small values, ``0x1122334455667788L`` / ``-0x10000L`` for big ones (Int64 / Int32 / Nativeint)."""
    if -0x10000 < v < 0x10000:
        return f"{v}{suffix}"
    return f"{'-' if v < 0 else ''}0x{abs(v):X}{suffix}"


class _Renderer:
    def __init__(self, reader: MemoryReader, names: Mapping[int, str] | None, limits: Limits) -> None:
        self.r = reader
        self.names = names or {}
        self.lim = limits
        self.nodes = 0
        self.active: set[int] = set()
        self.ws = reader.word_size

    # --- memory ------------------------------------------------------------------------------------
    def _name(self, ea: int) -> str:
        n = self.names.get(ea, "")
        if n:
            return n
        try:
            return self.r.name(ea)
        except (CamleonAnalysisError, ValueError):
            return _NO_NAME

    def _header(self, ea: int) -> Header | None:
        """Header of the static block whose first field is at ``ea`` (None: not one)."""
        try:
            h = decode_header(self.r.word(ea - self.ws))
        except (CamleonAnalysisError, ValueError):
            return None
        return h if h.is_static and 0 < h.wosize <= (1 << 20) else None

    def _words(self, ea: int, n: int) -> list[int]:
        return [self.r.word(ea + i * self.ws) for i in range(n)]

    # --- words -------------------------------------------------------------------------------------
    def word(self, w: int, depth: int, in_lists: bool = False) -> str:
        if w & 1:
            v = signed(w, 8 * self.ws) >> 1
            return "[]" if (in_lists and v == 0) else str(v)
        if w == 0:
            return "NULL"
        h = self._header(w)
        if h is None:
            n = self._name(w)
            return f"&{n}" if n else f"0x{w:X}"
        return self.block(w, h, depth)

    def block(self, ea: int, h: Header, depth: int) -> str:
        if ea in self.active or depth >= self.lim.depth or self.nodes >= self.lim.nodes:
            return "..."
        self.nodes += 1
        self.active.add(ea)
        try:
            return self._block(ea, h, depth)
        except (CamleonAnalysisError, ValueError, struct.error):
            return "<?>"
        finally:
            self.active.discard(ea)

    def _block(self, ea: int, h: Header, depth: int) -> str:
        tag = h.tag
        if tag == abi.Tag.STRING:
            total = h.wosize * self.ws
            raw = self.r.bytes(ea, total)
            length = total - 1 - raw[-1]
            if raw[-1] >= self.ws or length < 0:
                return "<bad string>"
            return _escape(raw[:length], self.lim.strlen)
        if tag == abi.Tag.DOUBLE:
            return float_text(struct.unpack("<d", self.r.bytes(ea, 8))[0])
        if tag == abi.Tag.DOUBLE_ARRAY:
            n = h.wosize * self.ws // 8
            vals = struct.unpack(f"<{n}d", self.r.bytes(ea, n * 8))
            shown = [float_text(v) for v in vals[: self.lim.items]]
            more = "; ..." if n > self.lim.items else ""
            return f"[|{'; '.join(shown)}{more}|]"
        if tag == abi.Tag.CUSTOM:
            return self._custom(ea, h)
        if tag in (abi.Tag.CLOSURE, abi.Tag.INFIX):
            code = self._name(self.r.word(ea)) if tag == abi.Tag.CLOSURE else ""
            return f"<fun {code}>" if code else "<closure>" if tag == abi.Tag.CLOSURE else f"<infix +{h.wosize}>"
        if tag == abi.Tag.OBJECT:
            return self._object(ea, h)
        if tag == abi.Tag.LAZY:
            return "<lazy>"
        if tag == abi.Tag.FORCING:
            return "<forcing lazy>"
        if tag == abi.Tag.FORWARD:
            return f"<forward {self.word(self.r.word(ea), depth + 1)}>"
        if tag == abi.Tag.CONT:
            return "<continuation>"
        if tag == abi.Tag.ABSTRACT:
            return f"<abstract {h.wosize * self.ws} bytes>"
        return self._structured(ea, h, depth)

    def _custom(self, ea: int, h: Header) -> str:
        ops = self.r.word(ea)
        name = self._name(ops) if ops and not ops & 1 else ""
        if h.wosize >= 2:
            payload = self.r.word(ea + self.ws)
            if "int64_ops" in name:
                return int_text(signed(payload, 64), "L")
            if "nativeint_ops" in name:
                return int_text(signed(payload, 64), "n")
            if "int32_ops" in name:
                return int_text(signed(payload, 32), "l")
        return f"<custom {name}>" if name else "<custom>"

    def _object(self, ea: int, h: Header) -> str:
        """An exception constructor ``[name; id]`` or an object ``[methods; id; ...]``."""
        first = self.r.word(ea)
        if first and not first & 1:
            hh = self._header(first)
            if hh is not None and hh.tag == abi.Tag.STRING:
                text = self._block(first, hh, 0)
                return f"<exn {text}>"
        return "<object>"

    def _class(self, w: int) -> str:
        """What an element is for the homogeneity test: imm / str / dbl / dba / custom ops / fun / struct."""
        if w & 1:
            return "imm"
        h = self._header(w)
        if h is None:
            return "ptr"
        if h.tag == abi.Tag.CUSTOM:
            ops = self.r.word(w)
            return f"custom {self._name(ops) if ops and not ops & 1 else ''}"
        if h.tag < abi.Tag.FORCING:
            return "struct"
        return f"tag{h.tag}"

    def _homogeneous(self, heads: list[int]) -> bool:
        """Elements of one OCaml list have one type: immediates and structured blocks may mix (a variant),
        everything else (strings, floats, custom blocks, closures) must all be of the same kind. ``(1, ["a"])``
        has the layout of a list ``1 :: ["a"]`` but an int next to a string cannot be one."""
        classes = {self._class(w) for w in heads}
        return len(classes) <= 1 or classes <= {"imm", "struct"}

    def _list_cells(self, ea: int) -> list[int] | None:
        """Addresses of the cells of the list starting at ``ea`` (None: not a list)."""
        cells: list[int] = []
        seen: set[int] = set()
        cur = ea
        while True:
            h = self._header(cur)
            if h is None or h.tag != 0 or h.wosize != 2 or cur in seen:
                return None
            seen.add(cur)
            cells.append(cur)
            tail = self.r.word(cur + self.ws)
            if tail == abi.VAL_EMPTYLIST:
                return cells if self._homogeneous([self.r.word(c) for c in cells[:64]]) else None
            if tail & 1 or tail == 0 or len(cells) > 4096:
                return None
            cur = tail

    def _structured(self, ea: int, h: Header, depth: int) -> str:
        if h.tag == 0 and h.wosize == 2:
            cells = self._list_cells(ea)
            if cells is not None:
                return self._list(cells, depth)
        shown = min(h.wosize, self.lim.items)
        fields = [self.word(w, depth + 1) for w in self._words(ea, shown)]
        if h.wosize > shown:
            fields.append("...")
        if h.tag == 0:
            return f"Some {fields[0]}" if h.wosize == 1 else f"({', '.join(fields)})"
        return f"#{h.tag}({', '.join(fields)})"

    def _list(self, cells: list[int], depth: int) -> str:
        heads = [self.r.word(c) for c in cells[: self.lim.items]]
        nested = any(not w & 1 and self._header(w) is not None and self._list_cells(w) is not None for w in heads)
        parts = [self.word(w, depth + 1, in_lists=nested) for w in heads]
        if len(cells) > len(heads):
            parts.append(f"... (+{len(cells) - len(heads)})")
        return f"[{'; '.join(parts)}]"


def render_word(
    reader: MemoryReader, word: int, names: Mapping[int, str] | None = None, limits: Limits = DEFAULT_LIMITS
) -> str:
    """Text of the value ``word`` (an immediate or a pointer to a static block)."""
    text = _Renderer(reader, names, limits).word(word, 0)
    return text if len(text) <= limits.chars else text[: limits.chars - 3] + "..."


def render_static(
    reader: MemoryReader, ea: int, names: Mapping[int, str] | None = None, limits: Limits = DEFAULT_LIMITS
) -> str | None:
    """Text of the static block whose first field is at ``ea`` (None: no static header there)."""
    r = _Renderer(reader, names, limits)
    h = r._header(ea)
    if h is None:
        return None
    text = r.block(ea, h, 0)
    return text if len(text) <= limits.chars else text[: limits.chars - 3] + "..."
