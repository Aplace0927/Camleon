"""A small reader for OCaml interface files (``.mli``): ``val`` / ``external`` items and their types.

Phase 2 / S1. Pure: no ``ida_*``. This is not an OCaml parser; it finds the top-level ``val`` and
``external`` items of a signature, splits their type at the top-level arrows (labelled and optional
arguments included) and keeps the doc comment that follows an item. Everything inside a nested
``sig ... end`` / ``struct ... end`` / ``object ... end`` is skipped. Ref: OCaml manual chapter 11
(type expressions, labels), ``parsing/lexer.mll`` (comments nest, strings inside comments).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Tok:
    kind: str  # id | tyvar | str | sym | doc
    text: str
    nl_before: int = 0  # newlines between the previous token (or comment) and this one


@dataclass(frozen=True, slots=True)
class Param:
    """One top-level argument of a function type."""

    label: str | None  # ``f`` for ``f:t`` and ``?f:t``, None when unlabelled
    optional: bool
    type: str  # printed type of the argument (without the label)


@dataclass(frozen=True, slots=True)
class FuncType:
    params: tuple[Param, ...]
    result: str

    @property
    def arity(self) -> int:
        return len(self.params)


@dataclass(slots=True)
class Item:
    kind: str  # val | external | type
    name: str  # ``map``, ``( ^ )`` as written is normalised to ``( ^ )``
    type_text: str = ""  # printed type
    ftype: FuncType | None = None
    prim: str = ""  # external: the native primitive name (``%``-primitives keep the ``%``)
    attrs: tuple[str, ...] = ()  # ``noalloc``, ``unboxed``, ``untagged``, ``builtin``...
    doc: str = ""
    alias: str = ""  # ``type t = <alias>`` (only a plain type name)
    fields: dict[str, str] = field(default_factory=dict)


_SYM3 = ("[@@", "[%%")
_SYM2 = ("->", "[@", "[%", "..", "::", ":=", "<-", "||", "&&", "**", ">]", "|]", "[|", ";;")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_']*")
_OPCHARS = frozenset("!$%&*+-./:<=>?@^|~")


def _skip_string(s: str, i: int) -> int:
    """``s[i]`` is the opening quote; index after the closing one (escapes honoured)."""
    n = len(s)
    i += 1
    while i < n:
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == '"':
            return i + 1
        i += 1
    return n


def _comment_end(s: str, i: int) -> int:
    """``s[i:i+2] == "(*"``; index after the matching ``*)`` (nested, strings inside are skipped)."""
    n = len(s)
    depth = 0
    while i < n:
        if s.startswith("(*", i) and not s.startswith("(*)", i):
            depth += 1
            i += 2
        elif s.startswith("*)", i):
            depth -= 1
            i += 2
            if depth == 0:
                return i
        elif s[i] == '"':
            i = _skip_string(s, i)
        elif s[i] == "'" and i + 2 < n and s[i + 2] == "'" and s[i + 1] != "\\":
            i += 3  # a character literal such as '"'
        else:
            i += 1
    return n


def tokenize(s: str) -> list[Tok]:
    """Tokens of an interface; ordinary comments are dropped, doc comments (``(** .. *)``) are kept."""
    out: list[Tok] = []
    i, n = 0, len(s)
    nl = 0
    while i < n:
        c = s[i]
        if c == "\n":
            nl += 1
            i += 1
        elif c in " \t\r\f":
            i += 1
        elif s.startswith("(*", i) and not s.startswith("(*)", i):
            j = _comment_end(s, i)
            body = s[i:j]
            if body.startswith("(**") and not body.startswith("(***") and body != "(**)":
                out.append(Tok("doc", body[3:-2].strip(), nl))
            nl = 0 if body.startswith("(**") else nl
            i = j
        elif c == '"':
            j = _skip_string(s, i)
            out.append(Tok("str", s[i + 1 : j - 1], nl))
            nl = 0
            i = j
        elif c == "'":
            m = _IDENT.match(s, i + 1)
            if m and not s.startswith("'", m.end()):
                out.append(Tok("tyvar", s[i : m.end()], nl))
                i = m.end()
            elif i + 2 < n and s[i + 2] == "'":
                out.append(Tok("sym", "'c'", nl))
                i += 3
            else:
                out.append(Tok("sym", "'", nl))
                i += 1
            nl = 0
        elif c.isalpha() or c == "_":
            m = _IDENT.match(s, i)
            assert m
            out.append(Tok("id", m.group(0), nl))
            nl = 0
            i = m.end()
        elif c.isdigit():
            j = i
            while j < n and (s[j].isalnum() or s[j] in "._"):
                j += 1
            out.append(Tok("sym", s[i:j], nl))
            nl = 0
            i = j
        else:
            for cand in _SYM3 + _SYM2:
                if s.startswith(cand, i):
                    out.append(Tok("sym", cand, nl))
                    i += len(cand)
                    break
            else:
                out.append(Tok("sym", c, nl))
                i += 1
            nl = 0
    return out


# --- type expressions ----------------------------------------------------------------------------
_OPEN = {"(": ")", "[": "]", "{": "}", "[@": "]", "[@@": "]", "[%": "]", "[%%": "]", "[|": "|]", "<": ">"}
_CLOSE = frozenset({")", "]", "}", "|]"})


def text_of(toks: list[Tok]) -> str:
    """Print tokens with the spacing OCaml code usually has (``'a list -> f:(int -> int) -> unit``)."""
    out: list[str] = []
    glue_next = True  # no space before the first token
    for i, t in enumerate(toks):
        x = f'"{t.text}"' if t.kind == "str" else t.text
        colon = x == ":" and _label_colon(toks, i)
        if not (glue_next or colon or x in (")", "]", ",", ";", "|]", ".")):
            out.append(" ")
        out.append(x)
        glue_next = colon or x in ("(", "[", "~", "?", "`", "[@", "[@@", "[|", ".")
    return "".join(out)


def _label_colon(toks: list[Tok], i: int) -> bool:
    """``toks[i]`` is the colon of a label (``f:`` / ``?f:``) rather than of ``(module S : T)`` / methods."""
    if toks[i].text != ":" or i == 0 or toks[i - 1].kind != "id":
        return False
    return i == 1 or toks[i - 2].text in ("->", "?", "(", "~")


def split_arrows(toks: list[Tok]) -> tuple[list[list[Tok]], list[Tok]]:
    """Split a type at its top-level ``->``: ``(argument segments, result segment)``."""
    stack: list[str] = []
    segs: list[list[Tok]] = [[]]
    for t in toks:
        x = t.text if t.kind == "sym" else ""
        if x in _OPEN:
            stack.append(_OPEN[x])
        elif x in _CLOSE:
            while stack and stack[-1] != x:
                stack.pop()
            if stack:
                stack.pop()
        elif x == ">" and stack and stack[-1] == ">":
            stack.pop()
        elif x == "->" and not stack:
            segs.append([])
            continue
        segs[-1].append(t)
    return segs[:-1], segs[-1]


def _strip_poly(toks: list[Tok]) -> list[Tok]:
    """``'a 'b. t`` -> ``t``."""
    i = 0
    while i < len(toks) and toks[i].kind == "tyvar":
        i += 1
    if i and i < len(toks) and toks[i].text == ".":
        return toks[i + 1 :]
    return toks


def parse_param(seg: list[Tok]) -> Param:
    optional = False
    label = None
    toks = seg
    if len(toks) >= 3 and toks[0].text == "?" and toks[1].kind == "id" and toks[2].text == ":":
        optional, label, toks = True, toks[1].text, toks[3:]
    elif len(toks) >= 2 and toks[0].kind == "id" and toks[1].text == ":":
        label, toks = toks[0].text, toks[2:]
    return Param(label, optional, text_of(toks))


def parse_function_type(toks: list[Tok]) -> FuncType:
    toks = _strip_poly(toks)
    args, res = split_arrows(toks)
    return FuncType(tuple(parse_param(a) for a in args), text_of(res))


# --- items ---------------------------------------------------------------------------------------
_START = frozenset({"val", "external", "exception", "open", "include", "class", "type", "module", "end"})
_OPENERS = frozenset({"sig", "struct", "object"})


def _op_name(toks: list[Tok]) -> tuple[str, int]:
    """Name after ``val`` / ``external``: ``map`` or ``( ^ )``; returns the name and tokens used."""
    if toks and toks[0].text == "(":
        j = 1
        while j < len(toks) and toks[j].text != ")":
            j += 1
        return "( " + "".join(t.text for t in toks[1:j]) + " )", j + 1
    return toks[0].text, 1


def operator_text(name: str) -> str | None:
    """``( ^ )`` -> ``^``; None when ``name`` is not an operator."""
    if name.startswith("( ") and name.endswith(" )"):
        return name[2:-2]
    return None


def _items(toks: list[Tok], ml: bool = False) -> list[tuple[str, list[Tok], list[Tok]]]:
    """Top-level items: ``(keyword, tokens after the keyword, doc tokens that follow)``.

    ``ml``: an implementation file (``let`` starts an item, ``begin`` opens a block closed by ``end``)."""
    starts_kw = _START | {"let"} if ml else _START
    openers = _OPENERS | {"begin"} if ml else _OPENERS
    out: list[tuple[str, list[Tok], list[Tok]]] = []
    depth = 0
    cur: tuple[str, list[Tok]] | None = None
    docs: list[Tok] = []
    prev = ""
    for t in toks:
        if t.kind == "doc":
            if cur is not None and depth == 0 and t.nl_before <= 1 and not docs:
                docs.append(t)
            continue
        txt = t.text if t.kind == "id" else ""
        if txt in openers:
            depth += 1
        elif txt == "end":
            depth -= 1
            if depth < 0:
                depth = 0
        starts = (
            depth == 0
            and txt in starts_kw
            and txt != "end"
            and not (txt in ("type", "module") and prev in ("with", "and", "module", "let"))
        )
        if starts:
            if cur is not None:
                out.append((cur[0], cur[1], docs))
            cur, docs = (txt, []), []
        elif cur is not None:
            cur[1].append(t)
        prev = t.text
    if cur is not None:
        out.append((cur[0], cur[1], docs))
    return out


def _attrs(toks: list[Tok]) -> tuple[list[Tok], tuple[str, ...]]:
    """Cut ``[@@noalloc]`` / ``[@unboxed]`` attributes out of ``toks``; names of the attributes."""
    out: list[Tok] = []
    names: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.kind == "sym" and t.text in ("[@", "[@@"):
            j = i + 1
            depth = 1
            while j < len(toks) and depth:
                if toks[j].text in ("[", "[@", "[@@", "[%"):
                    depth += 1
                elif toks[j].text == "]":
                    depth -= 1
                j += 1
            if i + 1 < len(toks) and toks[i + 1].kind == "id":
                names.append(toks[i + 1].text)
            i = j
            continue
        out.append(t)
        i += 1
    return out, tuple(names)


def parse_interface(src: str, ml: bool = False) -> list[Item]:
    """The ``val`` / ``external`` items and ``type t = prim`` aliases of the top level of ``src``.

    With ``ml`` the source is an implementation: only its ``external`` declarations are read."""
    items: list[Item] = []
    for kw, toks, docs in _items(tokenize(src), ml):
        doc = docs[0].text if docs else ""
        if kw in ("val", "external") and toks:
            name, used = _op_name(toks)
            rest = toks[used:]
            if not rest or rest[0].text != ":":
                continue
            rest = rest[1:]
            attrs: tuple[str, ...] = ()
            prim = ""
            rest, attrs = _attrs(rest)
            if kw == "external":
                eq = next((i for i, t in enumerate(rest) if t.text == "=" and t.kind == "sym"), None)
                if eq is None:
                    continue
                strs = []
                for t in rest[eq + 1 :]:  # the primitive names; whatever follows is another item
                    if t.kind != "str":
                        break
                    strs.append(t.text)
                prim = strs[-1] if strs else ""
                rest = rest[:eq]
            ft = parse_function_type(rest)
            items.append(Item(kw, name, text_of(_strip_poly(rest)), ft, prim, attrs, doc))
        elif kw == "type" and toks:
            # ``type t = int`` (no parameters, no constructors): alias used to read ``t -> t``
            if len(toks) == 3 and toks[1].text == "=" and toks[0].kind == "id" and toks[2].kind == "id":
                items.append(Item("type", toks[0].text, alias=toks[2].text))
    return items
