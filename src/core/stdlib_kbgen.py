"""Build the Stdlib knowledge base from ``.mli`` text (Phase 2 / S1). Pure: no ``ida_*``, no file access.

``scripts/gen_stdlib_kb.py`` feeds it the interface files of one or more OCaml versions and writes
``config/stdlib_kb.json``. The reader side is :mod:`src.core.stdlib_kb`. What is derived, per
``val`` / ``external`` of a module's top level:

* arity = the arrows of the top-level type (labelled and optional arguments count, the result of a
  function does not: ``val f : int -> (int -> int)`` has arity 1 in the *type* sense but the same
  arrow count as ``int -> int -> int`` only when written without parentheses);
* argument names: the label (``~f``, ``?cmp``), else the names used in the first code span of the doc
  that calls the function (``[sub s pos len]``), else a name from the argument type (``'a list`` -> ``l``);
* return kind (``bool`` / ``unit`` / ``int`` / ``float`` / ``string`` / ``list`` / ``option`` / ``other``);
* the exceptions the doc says it raises (``@raise``), the ``external`` primitive and ``[@@noalloc]``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from src.core import mlsig
from src.core.mlsig import FuncType, Item, Param

SCHEMA = 1

# C keywords and the names the plugin's own prototypes use: never an argument name.
RESERVED = frozenset(
    "auto break case char const continue default do double else enum extern float for goto if inline int long "
    "register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while "
    "bool true false NULL value env unit_t".split()
)  # fmt: skip

_PRIMS = {"int", "float", "string", "bool", "unit", "char", "bytes"}
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_']*")
_SIMPLE = re.compile(r"^[a-z][a-z0-9_]*'?$")
_OCAML_KEYWORDS = frozenset(
    "and as assert begin class do done downto else end exception external false for fun function if in "
    "include inherit let lazy match method module mutable new object of open or private rec sig struct "
    "then to true try type val virtual when while with".split()
)  # fmt: skip

# Short names for types that are a module's ``t`` (the first letters of the module name are not enough).
_MODULE_T = {
    "Buffer": "buf", "Hashtbl": "tbl", "Queue": "q", "Stack": "s", "Lazy": "l", "Bytes": "b", "String": "s",
    "Set": "s", "Map": "m", "Seq": "seq", "Random": "st", "Format": "fmt", "Scanf": "ic", "Lexing": "lexbuf",
    "Weak": "w", "Ephemeron": "e", "Atomic": "a", "Mutex": "m", "Condition": "c", "Semaphore": "sem",
    "Domain": "d", "Effect": "eff", "Obj": "o", "Option": "o", "Result": "r", "Either": "e", "Uchar": "u",
    "Complex": "z", "Digest": "d", "Printexc": "e", "Gc": "stat", "Dynarray": "a", "Array": "a", "List": "l",
    "Float": "x", "Int": "n", "Int32": "n", "Int64": "n", "Nativeint": "n", "Char": "c", "Bool": "b",
    "Out_channel": "oc", "In_channel": "ic", "Filename": "name", "Sys": "name", "Fun": "f", "Pair": "p",
    "Iarray": "a", "Bigarray": "a", "Arg": "spec", "Parsing": "env_", "Callback": "name", "Marshal": "buf",
}  # fmt: skip


def module_name(file_stem: str) -> str:
    """``list`` -> ``List``, ``camlinternalFormat`` -> ``CamlinternalFormat``, ``in_channel`` -> ``In_channel``."""
    return file_stem[:1].upper() + file_stem[1:]


# --- argument names ---------------------------------------------------------------------------------
def _clean(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_]", "_", name.rstrip("'"))
    if name in RESERVED or not name or name[0].isdigit():
        name = f"{name}_"
    return name


def _strip_parens(text: str) -> str:
    t = text.strip()
    while t.startswith("(") and t.endswith(")"):
        depth = 0
        for i, c in enumerate(t):
            depth += c == "("
            depth -= c == ")"
            if depth == 0 and i < len(t) - 1:
                return t
        t = t[1:-1].strip()
    return t


def name_for_type(text: str, module: str, aliases: Mapping[str, str]) -> str | None:
    """A short name for an argument of type ``text`` (None: nothing sensible)."""
    t = _strip_parens(text)
    if "->" in _top_level(t):
        return "f"
    if re.search(r"\blazy_t\b", t):
        return "l"
    base = t
    # the outermost type constructor is the last word at depth 0 (``'a list``, ``(int, 'a) Hashtbl.t``)
    words = _WORD.findall(_top_level(t).replace(".", " . ")) or []
    base = words[-1] if words else ""
    if t.startswith("'") and " " not in t:
        return "x"
    if base == "t":
        mod = re.search(r"([A-Z][A-Za-z0-9_]*)\.t$", t)
        owner = mod.group(1) if mod else module
        return _MODULE_T.get(owner, "t")
    base = aliases.get(base, base)
    if base not in _TYPE_NAMES and re.fullmatch(r"[a-z][a-z0-9_]{1,15}", base) and base not in _OCAML_KEYWORDS:
        return _clean(base)  # an abstract type of the module: its own name (``spec``, ``key``, ``acc``)
    table = _TYPE_NAMES
    return table.get(base)


_TYPE_NAMES = {
    "int": "n", "float": "x", "string": "s", "bytes": "b", "char": "c", "bool": "b", "unit": "unit",
    "list": "l", "array": "a", "option": "o", "ref": "r", "exn": "e", "in_channel": "ic",
    "out_channel": "oc", "format": "fmt", "format4": "fmt", "format6": "fmt", "int32": "n", "int64": "n",
    "nativeint": "n", "seq": "seq", "result": "r", "iarray": "a", "bigarray": "a", "lexbuf": "lexbuf",
    "queue": "q", "stack": "s", "buffer": "buf", "fpclass": "c",
}  # fmt: skip


def _top_level(text: str) -> str:
    """``text`` with everything inside brackets blanked out (so only depth-0 characters remain)."""
    out: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        c = text[i]
        if text.startswith("->", i):
            out.append("->" if depth == 0 else "  ")
            i += 2
            continue
        if c in "([{<":
            depth += 1
            out.append(" ")
        elif c in ")]}>":
            depth = max(0, depth - 1)
            out.append(" ")
        else:
            out.append(c if depth == 0 else " ")
        i += 1
    return "".join(out)


_CODE_SPAN = re.compile(r"\[([^\[\]]*)\]")


def names_from_doc(doc: str, module: str, fname: str, ft: FuncType) -> list[str] | None:
    """Names of the unlabelled arguments from the first ``[fname a b c]`` of the doc, if it fits."""
    positional = [p for p in ft.params if p.label is None]
    if not positional or not doc:
        return None
    for m in _CODE_SPAN.finditer(doc):
        words = m.group(1).split()
        if not words or words[0] not in (fname, f"{module}.{fname}"):
            continue
        args = [w for w in words[1:] if not w.startswith(("~", "?"))]
        if len(args) != len(positional):
            continue
        if all(_SIMPLE.match(w) and w not in _OCAML_KEYWORDS and w != fname for w in args):
            return [_clean(w) for w in args]
        return None  # the call shown has literals or patterns: do not guess
    return None


def derive_names(module: str, fname: str, ft: FuncType, doc: str, aliases: Mapping[str, str]) -> list[str]:
    """One name per parameter: label, else the doc's, else from the type, else ``a<i>``; unique."""
    from_doc = names_from_doc(doc, module, fname, ft)
    names: list[str | None] = []
    k = 0
    for p in ft.params:
        if p.label is not None:
            names.append(_clean(p.label))
        elif from_doc is not None:
            names.append(from_doc[k])
            k += 1
        else:
            names.append(name_for_type(p.type, module, aliases))
    out = [n if n else f"a{i}" for i, n in enumerate(names)]
    counts = {n: out.count(n) for n in out}
    seen: dict[str, int] = {}
    for i, n in enumerate(out):
        if counts[n] > 1:
            seen[n] = seen.get(n, 0) + 1
            out[i] = f"{n}{seen[n]}"
    # a numbered name must not collide with another name
    if len(set(out)) != len(out):
        out = [f"{n}_{i}" if out.count(n) > 1 else n for i, n in enumerate(out)]
    return out


# --- return kind ------------------------------------------------------------------------------------
def return_kind(result: str, aliases: Mapping[str, str]) -> str:
    t = _strip_parens(result).strip()
    if re.fullmatch(r"'\w+", t) or "->" in _top_level(t):
        return "other"
    t = aliases.get(t, t)
    if t in ("bool", "unit", "int", "float", "string"):
        return t
    words = _WORD.findall(_top_level(t))
    if words and re.search(r"\blist$", t):
        return "list"
    if words and re.search(r"\boption$", t):
        return "option"
    return "other"


_RAISE = re.compile(r"@raises?\s+(?:\[)?([A-Z][A-Za-z0-9_.]*)")


def raises_of(doc: str) -> list[str]:
    seen: list[str] = []
    for m in _RAISE.finditer(doc or ""):
        if m.group(1) not in seen:
            seen.append(m.group(1))
    return seen


# --- one module -------------------------------------------------------------------------------------
def _unwrap(text: str) -> str:
    return _strip_parens(text) if "->" not in _top_level(_strip_parens(text)) else text


def build_module(
    module: str, items: list[Item], impl_externals: Mapping[str, Item] | None = None
) -> dict[str, dict[str, Any]]:
    """The knowledge-base entries of one module: ``{name: entry}`` (first declaration of a name wins).

    ``impl_externals``: the ``external`` declarations of the ``.ml`` (a ``val`` of the interface that the
    implementation declares as an external gets its primitive and ``noalloc``)."""
    impl_externals = impl_externals or {}
    aliases = {it.name: it.alias for it in items if it.kind == "type" and it.alias in _PRIMS}
    out: dict[str, dict[str, Any]] = {}
    for it in items:
        if it.kind not in ("val", "external") or it.ftype is None or it.name in out:
            continue
        ft = it.ftype
        names = derive_names(module, it.name.strip("( )"), ft, it.doc, aliases)
        e: dict[str, Any] = {"n": ft.arity, "r": return_kind(ft.result, aliases)}
        if ft.arity:
            e["a"] = names
            kinds = "".join("?" if p.optional else "~" if p.label else "-" for p in ft.params)
            if set(kinds) != {"-"}:
                e["k"] = kinds
        rs = raises_of(it.doc)
        if rs:
            e["x"] = rs
        ext = it if it.kind == "external" else impl_externals.get(it.name)
        if ext is not None and ext.prim:
            e["e"] = ext.prim
            if "noalloc" in ext.attrs:
                e["na"] = 1
        e["t"] = it.type_text
        out[it.name] = e
    return out


def prim_kinds(items_by_module: Mapping[str, list[Item]]) -> dict[str, str]:
    """C primitives declared ``-> bool`` / ``-> unit`` (conflicting declarations are dropped)."""
    res: dict[str, str | None] = {}
    for items in items_by_module.values():
        aliases = {it.name: it.alias for it in items if it.kind == "type" and it.alias in _PRIMS}
        for it in items:
            if it.kind != "external" or it.ftype is None or not it.prim or it.prim.startswith("%"):
                continue
            kind = return_kind(it.ftype.result, aliases)
            if kind not in ("bool", "unit"):
                kind = "other"
            if it.prim in res and res[it.prim] != kind:
                res[it.prim] = None
            else:
                res.setdefault(it.prim, kind)
    return {p: k for p, k in sorted(res.items()) if k in ("bool", "unit")}


def build_version(
    sources: Mapping[str, str], impl_sources: Mapping[str, str] | None = None
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, str]]:
    """``({module: {name: entry}}, {C primitive: kind})`` from ``{file stem: .mli text}`` (and the ``.ml`` texts)."""
    impl_sources = impl_sources or {}
    items_by_module: dict[str, list[Item]] = {}
    impl_by_module: dict[str, list[Item]] = {}
    for stem, text in sorted(sources.items()):
        m = module_name(stem)
        items_by_module[m] = mlsig.parse_interface(text)
        if stem in impl_sources:
            impl_by_module[m] = [it for it in mlsig.parse_interface(impl_sources[stem], ml=True) if it.kind == "external"]
    mods = {
        m: build_module(m, its, {it.name: it for it in impl_by_module.get(m, [])})
        for m, its in items_by_module.items()
    }
    # An ``external`` of a ``.ml`` is believed only where the interface declares the same name with the same arity and
    # result (``bigarray.ml`` links primitives through ``external get1 : unit -> unit = "caml_ba_get_1"``).
    confirmed: dict[str, list[Item]] = {}
    for m, its in items_by_module.items():
        vals = {it.name: it for it in its if it.kind == "val" and it.ftype is not None}
        aliases = {it.name: it.alias for it in its if it.kind == "type" and it.alias in _PRIMS}
        ok = []
        for ext in impl_by_module.get(m, []):
            v = vals.get(ext.name)
            if v is not None and ext.ftype is not None and v.ftype is not None and v.ftype.arity == ext.ftype.arity \
                    and return_kind(v.ftype.result, aliases) == return_kind(ext.ftype.result, aliases):
                ok.append(ext)
        confirmed[m] = its + ok
    return {m: v for m, v in mods.items() if v}, prim_kinds(confirmed)


_MATERIAL = ("n", "r", "e", "na")


def merge_versions(per_version: Mapping[str, tuple[dict[str, dict[str, dict[str, Any]]], dict[str, str]]],
                   reference: str) -> dict[str, Any]:
    """One document: the reference version's entries, plus the ones only other versions have, plus
    ``deltas`` = for each other version the entries whose arity, return kind or primitive differ."""
    ref_mods, ref_prims = per_version[reference]
    base = {m: dict(v) for m, v in ref_mods.items()}
    prims = dict(ref_prims)
    order = [v for v in per_version if v != reference]
    for v in order:  # entries (and primitives) the reference lacks
        for m, names in per_version[v][0].items():
            for n, e in names.items():
                base.setdefault(m, {}).setdefault(n, e)
        for p, k in per_version[v][1].items():
            prims.setdefault(p, k)
    deltas: dict[str, dict[str, Any]] = {}
    for v in order:  # only what matters to a binary: arity, return kind, primitive (never docs or names)
        d: dict[str, Any] = {}
        mods = per_version[v][0]
        for m, names in base.items():
            for n, e in names.items():
                other = mods.get(m, {}).get(n)
                if other is not None and any(other.get(k) != e.get(k) for k in _MATERIAL):
                    d[f"{m}\t{n}"] = other
        if d:
            deltas[v] = d
    return {
        "schema": SCHEMA,
        "reference": reference,
        "versions": sorted(per_version),
        "modules": {m: dict(sorted(n.items())) for m, n in sorted(base.items())},
        "prims": dict(sorted(prims.items())),
        "deltas": deltas,
    }


__all__ = [
    "Param", "build_module", "build_version", "derive_names", "merge_versions", "module_name",
    "name_for_type", "names_from_doc", "prim_kinds", "raises_of", "return_kind",
]  # fmt: skip
