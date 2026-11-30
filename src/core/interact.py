"""Text and decoding behind the pseudocode interactions (Phase 2 / U2). Pure: no ``ida_*`` (contract C1).

The Hex-Rays adapter (``src/modules/hexrays_interact.py``) finds *what* is under the mouse or the
cursor; everything it then says or does is decided here, so it can be unit tested without IDA:

* :func:`tagged_hint`: a numeric constant read as an OCaml immediate (``15 = Val_long(7)``, a
  character when printable, ``true`` / ``()`` / ``[]`` / ``None`` for 3 and 1);
* :func:`closure_hint`, :func:`frame_hint`, :func:`field_hint`, :func:`block_shape`: the lines of
  the hover hints and of the "Show closure" / "Show block shape" output;
* :func:`to_ocaml`: a best-effort OCaml-like spelling of a pseudocode expression (the *Copy as
  OCaml* action). The adapter converts a ``cexpr_t`` into a small :class:`Node` tree, the
  renderer never sees Hex-Rays types;
* :func:`chunk_bytes`, :func:`literals_in`, :func:`literal_at`, :func:`string_candidates`: the
  ``STR8("..")`` words and the ``"go" -> 1`` literals of a string match, tied back to the static
  strings of the program.

Ref: runtime/caml/mlvalues.h (``Val_long``, ``Val_int``), asmcomp/strmatch.ml (string words).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from src.core import abi, tags
from src.core.frametable import FrameDescr
from src.core.header import Header
from src.core.init_view import InitField, UnitInit, pretty_symbol
from src.core.mangling import SymKind, parse_symbol

WORD_BITS = abi.WORD_SIZE * 8
WORD_MASK = (1 << WORD_BITS) - 1
MAX_HINT_LINES = 12

# --- hover hints ------------------------------------------------------------------------------------


def hint_payload(lines: Sequence[str]) -> tuple[str, int] | None:
    """``(text, important_lines)`` of a Hex-Rays hint (None when there is nothing to say)."""
    kept = [ln for ln in lines if ln][:MAX_HINT_LINES]
    return ("\n".join(kept), len(kept)) if kept else None


def _char_text(k: int) -> str | None:
    """``'a'`` for a printable ASCII code (the only characters worth showing), else None."""
    if not 0x20 <= k <= 0x7E:
        return None
    return "'\\''" if k == 0x27 else "'\\\\'" if k == 0x5C else f"'{chr(k)}'"


def tagged_hint(word: int) -> str | None:
    """``15 = Val_long(7)`` for the machine word ``word`` (None: even, so not an OCaml immediate).

    ``1`` and ``3`` also name the immediates they are used for (``false`` / ``()`` / ``[]`` / ``None``,
    ``true``); a value in ``32 .. 126`` is also a character (``195 = Val_long(97) = 'a'``).
    """
    word &= WORD_MASK
    if not word & 1:
        return None
    k = word >> 1 if word < 1 << (WORD_BITS - 1) else (word >> 1) - (1 << (WORD_BITS - 1))
    if word >= 1 << (WORD_BITS - 1):
        shown = str(word - (1 << WORD_BITS))  # as Hex-Rays shows it: -5
    else:
        shown = f"{word} (0x{word:X})" if word >= 0x100 else str(word)
    parts = [shown, f"Val_long({k})"]
    if word == abi.VAL_FALSE:
        parts.append("false = () = [] = None")
    elif word == abi.VAL_TRUE:
        parts.append("true")
    elif (ch := _char_text(k)) is not None:
        parts.append(ch)
    return " = ".join(parts)


# Beyond this a constant is a bit pattern (header, closinfo, mask), not a number somebody wrote.
MAX_PLAUSIBLE_INT = 1 << 47


def number_hint(value: int) -> str | None:
    """Hint of a constant as Hex-Rays shows it (any sign, any width up to a machine word)."""
    word = value & WORD_MASK
    signed = word - (1 << WORD_BITS) if word >> (WORD_BITS - 1) else word
    if abs(signed) >= MAX_PLAUSIBLE_INT:
        return None
    return tagged_hint(word)


def field_hint(ui: UnitInit, f: InitField) -> list[str]:
    """The init-view summary line of one module field (``S02_closures.add [0]: closure -> ...``)."""
    desc = f"{f.kind}  {f.value_desc}".rstrip()
    lines = [f"{ui.unit}.{f.name}  [{f.index}]  {desc}"]
    if f.target is not None and f.kind == "closure":
        lines.append(f"code 0x{f.target:X}")
    elif f.value is not None:
        lines.append(f"value 0x{f.value:X}")
    return lines


def closure_arity_text(arity: int) -> str:
    """``arity 2`` / ``arity 2 tupled`` for a signed closinfo arity."""
    return f"arity {abs(arity)}" + (" tupled" if arity < 0 else "")


def closure_hint(
    kind: str,
    *,
    nargs: int,
    target_name: str | None,
    target_ea: int | None,
    arity: int | None,
    has_env: bool | None = None,
) -> list[str]:
    """Hint of ``APPLY(f, ..)`` / ``PARTIAL(f, ..)``: arity, code target, how saturated the call is."""
    head = f"{kind}: {nargs} argument{'s' if nargs != 1 else ''}"
    bits: list[str] = []
    if arity is not None:
        bits.append(closure_arity_text(arity))
    if has_env:
        bits.append("captures an environment")
    lines = [head + (f"  ({', '.join(bits)})" if bits else "")]
    if target_ea is not None:
        label = (target_name or "").removeprefix("caml")  # keeps the stamp: ``S02_closures.fun_474``
        lines.append(f"code: {label}  0x{target_ea:X}" if label else f"code: 0x{target_ea:X}")
    if arity is not None and nargs:
        a = 1 if arity < 0 else arity  # a tupled function (``caml_tuplifyN``) takes its arguments as one tuple
        if kind == "PARTIAL" or nargs < a:
            lines.append(f"partial application: {a - nargs} argument{'s' if a - nargs != 1 else ''} missing")
        elif nargs == a:
            lines.append("saturated call")
        else:
            lines.append(f"over-application: the result is applied to {nargs - a} more argument(s)")
    return lines


def frame_hint(d: FrameDescr) -> list[str]:
    """The frametable record of a call: frame size, live roots, allocation, source location."""
    if d.return_to_c:
        return ["frametable: return to C (runtime stack boundary)"]
    roots = ", ".join(str(r) for r in d.live) if d.live else "none"
    lines = [f"frametable: frame {d.frame_size} bytes, {len(d.live)} live root{'s' if len(d.live) != 1 else ''}"]
    lines.append(f"live roots: {roots}")
    if d.alloc_lengths is not None:
        lines.append(
            "allocates " + " + ".join(str(n + 1) for n in d.alloc_lengths) + " words" if d.alloc_lengths
            else "GC poll point"
        )
    loc = d.location
    if loc is not None:
        lines.append(f"source: {loc.format()}" + (f"  ({loc.defname})" if loc.defname else ""))
        chain = d.debuginfo or ()
        if len(chain) > 1:
            lines.append(f"inlined into {chain[-1].format()}")
    return lines


def tag_label(tag: int) -> str:
    """``Closure_tag`` for a runtime tag, ``0 (tuple / record / first constructor)`` for a block tag."""
    name = tags.tag_name(tag)
    if name:
        return f"{name} ({tag})"
    if tag == 0:
        return "0 (tuple / record / first non-constant constructor)"
    return f"{tag} (constructor #{tag} with arguments)"


def block_shape(ea: int, header_word: int, h: Header, text: str | None, name: str = "") -> list[str]:
    """Lines of *Show block shape*: header, tag, size, colour and the static value as source text."""
    shown = _sym(name)
    lines = [f"block 0x{ea:X}" + (f"  {shown}" if shown else "")]
    lines.append(f"header 0x{header_word & WORD_MASK:016X} at 0x{ea - abi.WORD_SIZE:X}")
    lines.append(f"tag {tag_label(h.tag)}")
    lines.append(f"wosize {h.wosize} word{'s' if h.wosize != 1 else ''} ({h.wosize * abi.WORD_SIZE} bytes)")
    lines.append("colour " + ("static data (not markable)" if h.is_static else str(h.color)))
    if text:
        lines.append(f"value: {text}")
    return lines


# --- Copy as OCaml ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Node:
    """A pseudocode expression reduced to what the OCaml spelling needs.

    ``kind``: ``num`` (``value`` is the number Hex-Rays shows), ``name`` (local or symbol, ``text``),
    ``str`` (string literal, ``text`` is the content), ``call`` (``text`` = callee, ``args``),
    ``member`` (``args[0]`` is the base, ``text`` the field name), ``bin`` / ``un`` (``text`` = the C
    operator), ``cast`` (one arg), ``assign`` (``args`` = target, value) and ``raw`` (``text`` as is).
    """

    kind: str
    text: str = ""
    args: tuple[Node, ...] = ()
    value: int | None = None


def num(value: int) -> Node:
    return Node("num", str(value), value=value)


def name(text: str) -> Node:
    return Node("name", text)


def call(callee: str, *args: Node) -> Node:
    return Node("call", callee, tuple(args))


_ATOM, _APP, _MUL, _ADD, _CMP, _AND, _OR, _ASG = 100, 90, 70, 60, 40, 30, 20, 10

_BIN_OPS: dict[str, tuple[str, int]] = {
    "*": ("*", _MUL), "/": ("/", _MUL), "%": ("mod", _MUL),
    "+": ("+", _ADD), "-": ("-", _ADD),
    "<<": ("lsl", 80), ">>": ("asr", 80), "&": ("land", _MUL), "|": ("lor", _ADD), "^": ("lxor", _ADD),
    "==": ("=", _CMP), "!=": ("<>", _CMP), "<": ("<", _CMP), ">": (">", _CMP), "<=": ("<=", _CMP), ">=": (">=", _CMP),
    "&&": ("&&", _AND), "||": ("||", _OR),
}  # fmt: skip
_ML_BIN = {"ml_add": "+", "ml_sub": "-", "ml_mul": "*", "ml_div": "/", "ml_mod": "mod"}
_IMM_NAMES = {"Val_false": "false", "Val_true": "true", "Val_unit": "()", "Val_none": "None", "Val_emptylist": "[]"}
_UNARY_CALLS = {
    "Is_long": "Obj.is_int", "Is_block": "Obj.is_block", "Tag_val": "Obj.tag", "Wosize_val": "Obj.size",
}  # fmt: skip
_PASS_THROUGH = frozenset({"Long_val", "Double_val", "Int32_val", "Int64_val", "Nativeint_val"})
_NEEDS_VALUE_ARGS = frozenset({"APPLY", "PARTIAL", *_ML_BIN, "ml_neg", "Val_not", "RAISE", "RERAISE"})


def quote(text: str) -> str:
    """An OCaml string literal for ``text``."""
    out = ['"']
    for ch in text:
        out.append(
            {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\t": "\\t", "\r": "\\r"}.get(ch)
            or (f"\\x{ord(ch):02x}" if ord(ch) < 0x20 or ord(ch) == 0x7F else ch)
        )
    out.append('"')
    return "".join(out)


def _sym(text: str) -> str:
    """``camlS02_closures.add_274`` -> ``S02_closures.add``, ``camlStdlib__Printf.f_9`` -> ``Stdlib.Printf.f``."""
    if not text.startswith("caml"):
        return text
    out = pretty_symbol(text)
    if out == text:
        sym = parse_symbol(text)
        if sym.kind is SymKind.MODULE_BLOCK and sym.unit:
            out = sym.unit
    return out.replace("__", ".")


def _paren(r: tuple[str, int], need: int) -> str:
    return f"({r[0]})" if r[1] < need else r[0]


def _int_text(k: int) -> tuple[str, int]:
    return (f"({k})", _ATOM) if k < 0 else (str(k), _ATOM)


def _num(n: Node, tagged: bool) -> tuple[str, int]:
    v = (n.value or 0) & WORD_MASK
    if tagged and v & 1:
        k = v >> 1 if v < 1 << (WORD_BITS - 1) else (v >> 1) - (1 << (WORD_BITS - 1))
        return _int_text(k)
    signed = v - (1 << WORD_BITS) if v >> (WORD_BITS - 1) else v
    return _int_text(signed)


def _render(n: Node, tagged: bool) -> tuple[str, int]:
    """``(text, precedence)``; ``tagged``: a number here is an OCaml value (odd = ``Val_long``)."""
    k = n.kind
    if k == "num":
        return _num(n, tagged)
    if k == "name":
        return _sym(n.text), _ATOM
    if k == "str":
        return quote(n.text), _ATOM
    if k == "cast":
        return _render(n.args[0], tagged)
    if k == "raw":
        return n.text, _ATOM
    if k == "member":
        base = n.args[0]
        if base.kind == "name" and base.text.startswith("caml"):
            return f"{_sym(base.text)}.{n.text}", _ATOM
        return f"{_paren(_render(base, False), _ATOM)}.{n.text}", _ATOM
    if k == "un":
        x = n.args[0]
        if n.text == "-":
            return f"-{_paren(_render(x, tagged), _ATOM)}", _APP
        if n.text == "!":
            return f"not {_paren(_render(x, False), _ATOM)}", _APP
        if n.text == "~":
            return f"lnot {_paren(_render(x, False), _ATOM)}", _APP
        if n.text == "*":
            return f"!{_paren(_render(x, False), _ATOM)}", _APP
        if n.text == "&":
            return _render(x, tagged)
        return n.text + _paren(_render(x, tagged), _ATOM), _APP
    if k == "bin":
        op, prec = _BIN_OPS.get(n.text, (n.text, _CMP))
        # operators of the pseudocode work on machine integers (tagged arithmetic is ``ml_*`` by now)
        lhs = _paren(_render(n.args[0], False), prec)
        rhs = _paren(_render(n.args[1], False), prec + 1)
        return f"{lhs} {op} {rhs}", prec
    if k == "assign":
        lhs, rhs = n.args
        if n.text != "=":
            return n.text, _ATOM
        value = _paren(_render(rhs, True), _ASG)
        if lhs.kind == "name":
            return f"let {_sym(lhs.text)} = {value}", _ASG
        return f"{_paren(_render(lhs, False), _APP)} <- {value}", _ASG
    if k == "call":
        return _render_call(n, tagged)
    return n.text, _ATOM


def _field_chain(n: Node) -> tuple[Node, list[Node]]:
    """``Field(x, i, j)`` / ``Field(Field(x, i), j)`` -> ``(x, [i, j])``."""
    base, idx = n.args[0], list(n.args[1:])
    while base.kind == "call" and base.text == "Field" and len(base.args) >= 2:
        idx = list(base.args[1:]) + idx
        base = base.args[0]
    return base, idx


def _index(i: Node) -> str:
    while i.kind == "call" and i.text == "Long_val" and len(i.args) == 1:
        i = i.args[0]
    return _render(i, False)[0]


def _render_call(n: Node, tagged: bool) -> tuple[str, int]:
    f, args = n.text, n.args
    if f in ("Val_long", "Val_int") and len(args) == 1:
        a = args[0]
        while a.kind == "cast":
            a = a.args[0]
        if a.kind == "num":
            return _num(Node("num", a.text, value=a.value), False)
        return _render(a, False)
    if f in ("APPLY", "PARTIAL") and len(args) >= 2:
        shown = [_paren(_render(a, True), _ATOM) for a in args]
        return " ".join(shown), _APP
    if f in _IMM_NAMES and not args:
        return _IMM_NAMES[f], _ATOM
    if f in _PASS_THROUGH and len(args) == 1:
        return _render(args[0], False)
    if f in _ML_BIN and len(args) == 2:
        op = _ML_BIN[f]
        prec = _MUL if op in ("*", "/", "mod") else _ADD
        return f"{_paren(_render(args[0], True), prec)} {op} {_paren(_render(args[1], True), prec + 1)}", prec
    if f == "ml_neg" and len(args) == 1:
        return f"-{_paren(_render(args[0], True), _ATOM)}", _APP
    if f == "Val_not" and len(args) == 1:
        return f"not {_paren(_render(args[0], True), _ATOM)}", _APP
    if f == "Field" and len(args) >= 2:
        base, idx = _field_chain(n)
        return f"{_paren(_render(base, False), _ATOM)}" + "".join(f".({_index(i)})" for i in idx), _ATOM
    if f == "STR8" and len(args) == 1 and args[0].kind == "str":
        return quote(args[0].text), _ATOM
    if f in _UNARY_CALLS and len(args) == 1:
        return f"{_UNARY_CALLS[f]} {_paren(_render(args[0], False), _ATOM)}", _APP
    if f == "CLOSINFO":
        return f"CLOSINFO({', '.join(_render(a, False)[0] for a in args)})", _ATOM
    value_args = f in _NEEDS_VALUE_ARGS or f.startswith("caml")
    if not args:
        return f"{_sym(f)} ()", _APP
    shown = [_paren(_render(a, value_args), _ATOM) for a in args]
    return " ".join([_sym(f), *shown]), _APP


def to_ocaml(node: Node) -> str:
    """Best-effort OCaml spelling of a pseudocode expression.

    ``ml_add(a, b)`` -> ``a + b``, ``Val_long(k)`` -> ``k``, ``Field(x, i)`` -> ``x.(i)``,
    ``APPLY(f, a)`` -> ``f a``, ``STR8("go")`` -> ``"go"``; an odd constant in a value position
    (an argument of ``APPLY`` / ``ml_add`` / a user function, the selection itself) is the
    ``Val_long`` it encodes. Anything it does not know is kept as the call ``f a b``.
    """
    return _render(node, True)[0]


# --- string words -------------------------------------------------------------------------------------

_HEX_ESC = re.compile(r"\\x([0-9A-Fa-f]{2})")


def chunk_bytes(text: str) -> bytes:
    """Bytes of the content of a ``STR8("..")`` node: UTF-8 text, ``\\xNN`` for a byte of a split character."""
    out = bytearray()
    pos = 0
    for m in _HEX_ESC.finditer(text):
        out += text[pos : m.start()].encode("utf-8", "surrogatepass")
        out.append(int(m.group(1), 16))
        pos = m.end()
    out += text[pos:].encode("utf-8", "surrogatepass")
    return bytes(out)


def _unescape(inner: str) -> bytes | None:
    """The bytes of the inside of a literal written by ``strconst.literal`` (None: not such a literal)."""
    out = bytearray()
    i, n = 0, len(inner)
    while i < n:
        ch = inner[i]
        if ch != "\\":
            out += ch.encode("utf-8", "surrogatepass")
            i += 1
            continue
        if i + 1 >= n:
            return None
        nxt = inner[i + 1]
        if nxt in '"\\':
            out += nxt.encode()
            i += 2
        elif nxt in "ntr":
            out.append({"n": 10, "t": 9, "r": 13}[nxt])
            i += 2
        elif nxt == "x" and _HEX_ESC.fullmatch(inner[i : i + 4] or ""):
            out.append(int(inner[i + 2 : i + 4], 16))
            i += 4
        else:
            return None
    return bytes(out)


def literals_in(line: str) -> list[tuple[int, int, bytes]]:
    """``(start, end, content)`` of every double-quoted literal of ``line`` (``end`` exclusive)."""
    out: list[tuple[int, int, bytes]] = []
    i, n = 0, len(line)
    while i < n:
        if line[i] != '"':
            i += 1
            continue
        j = i + 1
        while j < n and line[j] != '"':
            j += 2 if line[j] == "\\" else 1
        if j >= n:
            break
        data = _unescape(line[i + 1 : j])
        if data is not None:
            out.append((i, j + 1, data))
        i = j + 1
    return out


def literal_at(line: str, col: int) -> bytes | None:
    """Content of the literal of ``line`` that covers column ``col`` (None: the cursor is elsewhere)."""
    for start, end, data in literals_in(line):
        if start <= col < end:
            return data
    return None


def match_comment_strings(lines: Iterable[str]) -> list[bytes]:
    """Every literal of the ``// match`` / ``// string`` comment lines of a function (in order, no duplicates)."""
    out: list[bytes] = []
    for line in lines:
        s = line.strip()
        if not s.startswith("//"):
            continue
        for _a, _b, data in literals_in(s):
            if data not in out:
                out.append(data)
    return out


def word_matches(string: bytes, chunk: bytes) -> bool:
    """Can ``chunk`` be a word of the string match on ``string``? (strmatch.ml: 8 bytes, or the padded last word)."""
    ws = abi.WORD_SIZE
    if not chunk or len(chunk) > ws:
        return False
    if len(chunk) == ws:
        return any(string[i : i + ws] == chunk for i in range(0, len(string) - ws + 1, ws))
    return len(string) >= len(chunk) and len(string) % ws == len(chunk) and string.endswith(chunk)


def string_candidates(strings: Iterable[tuple[int, bytes]], chunk: bytes, only: Sequence[bytes] | None = None) -> list[int]:
    """Addresses of the static strings that ``chunk`` can come from, ``only`` limiting them to given contents."""
    allowed = None if only is None else set(only)
    return [ea for ea, data in strings if (allowed is None or data in allowed) and word_matches(data, chunk)]
