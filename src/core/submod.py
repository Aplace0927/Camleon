"""Sub-modules, functor results and functor arguments as module blocks (Phase 2 / S4). Pure (C1).

A unit's module block ``camlFoo`` holds one word per top-level binding (WP1.5). A *nested*
``module M = struct ... end`` is one more block, stored in a field of its parent:

* **non-flambda** (ABI doc section 11, "Phase 2 / S4"): the members of every sub-module are first
  stored into *hidden* slots of the unit's own block (pre-order: ``base, twice, Inner, k, add,
  Deep, z, mul, use``), then ``camlFoo.entry`` allocates one block per sub-module whose words are
  loads of those slots (``movq 120(%rdi), %rax; movq %rax, 8(%rsi)``) and stores it into its slot
  (``Outer`` at ``camlFoo[0]``, ``Inner`` at the hidden slot of the same pre-order).
  Constants (``let base = 100``) are immediates in the allocation, with no name.
* **flambda**: the unit block holds the *address* of a static block (``camlFoo__Pmakeblock_N``)
  whose words are closures, constants and further static blocks.
* **functor applications** (``module MA = Make (A)``): ``call Make``; the result is a block the
  functor body allocated (:mod:`src.core.functor`); under flambda it is a static block like any
  other sub-module.

Names come from three kinds of evidence: the *code symbols* of closures (as for module fields),
and the frametable *scopes* (``Debuginfo`` ``defname``, present with ``-g``): the allocation of a
block is attributed to the scope of its **parent** (``Unit.Outer.Inner`` for the block of
``Deep``), the call that applies a functor to the binding being defined (``Unit.MA``), and a
function to the module it is defined in (``Unit.Outer.Inner.add``). Everything is optional: with
no scopes sub-modules are typed as ``field_<i>``.

The result of :func:`build_forest` is a :class:`Forest`: one :class:`SubModule` per sub-module
block (type name, member names, which members are sub-modules) plus the names/types the unit's
own block should use for those slots.

Ref: asmcomp/cmm_helpers.ml (module blocks), bytecomp/translmod.ml (``transl_structure``,
``enter_module_definition`` scopes), asmcomp/emitaux.ml (``emit_frames``: debuginfo defname).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from src.core.errors import CamleonAnalysisError
from src.core.functor import (
    W_BLOCK,
    W_CLOSURE,
    W_IMM,
    W_STATIC,
    FunctorShape,
)
from src.core.header import read_header
from src.core.memory import MemoryReader
from src.core.mangling import parse_symbol
from src.core.modblock import (
    K_BLOCK,
    K_CLOSURE,
    K_INT,
    K_UNKNOWN,
    S_SCOPE,
    TYPE_PREFIX,
    Hint,
    ModuleField,
    ValueInfo,
    Word,
    binding_name_from_symbol,
    describe_static_value,
    fallback_name,
    name_fields,
    sanitize_field_name,
)

SEP = "__"  # between the components of a sub-module type name
S_FOREIGN = "foreign-symbol"  # a closure symbol of another unit (functor results, includes)

# Hint kind used for names that come from a scope (handled by :func:`name_hints`)
H_SCOPE = "scope"

MAX_DEPTH = 8
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")
# a foreign closure symbol names a member only when this many closures of that unit are in the
# block: functor instances and includes copy whole modules, `let h = List.map` is one closure
_FOREIGN_MIN = 4


# --------------------------------------------------------------------------- scopes


def split_defname(defname: str | None, unit: str) -> tuple[str, ...] | None:
    """``"S17_modules2.Outer.Inner"`` -> ``("Outer", "Inner")``; ``None`` for another unit or an
    empty scope (``"S17_modules2"`` -> ``()``). Components must be plain identifiers."""
    if not defname:
        return None
    if defname == unit:
        return ()
    if not defname.startswith(unit + "."):
        return None
    parts = tuple(defname[len(unit) + 1 :].split("."))
    return parts if all(_IDENT.match(p) for p in parts) else None


def function_module_path(defname: str | None, unit: str, fn_name: str) -> tuple[str, ...] | None:
    """Module path a function is defined in: ``("Outer", "Inner")`` for the defname
    ``Unit.Outer.Inner.add`` of function ``add``; ``None`` if the defname is not the function's."""
    p = split_defname(defname, unit)
    if p is None or not p or p[-1] != fn_name:
        return None
    return p[:-1]


@dataclass(frozen=True, slots=True)
class Scopes:
    """Frametable scope evidence, all paths relative to the unit (``()`` = the unit itself).

    ``alloc[call_ea]``: scope of the allocation made by the call at ``call_ea``;
    ``call[call_ea]``: scope of a call (functor application: the binding being defined);
    ``func[code_ea]``: module path the function at ``code_ea`` is defined in.
    """

    alloc: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    call: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    func: Mapping[int, tuple[str, ...]] = field(default_factory=dict)


# --------------------------------------------------------------------------- result model


@dataclass(frozen=True, slots=True)
class SubField:
    """One member of a sub-module struct."""

    index: int
    name: str
    source: str  # modblock S_* constant, S_SCOPE or S_FOREIGN
    kind: str  # modblock K_* constant (``block`` for a sub-module member)
    child: str | None = None  # struct name of the sub-module this member points to
    value: int | None = None  # address of the static value when known

    @property
    def recovered(self) -> bool:
        return self.source != "fallback"


@dataclass(frozen=True, slots=True)
class SubModule:
    """A sub-module block: struct ``type_name`` with ``fields``.

    ``origin``: ``alloc`` (built by the entry), ``static`` (flambda image) or ``functor``
    (result of applying ``functor``). ``slot`` is the unit-block slot holding it (``None`` for a
    static block that is only referenced from its parent); ``ea`` its static address.
    """

    type_name: str
    path: tuple[str, ...]  # name components (``field_<i>`` for the unnamed ones)
    named: bool
    origin: str
    fields: tuple[SubField, ...]
    slot: int | None = None
    ea: int | None = None
    functor: str = ""  # origin == "functor": the functor's symbol
    functor_unit: str = ""
    call_ea: int | None = None

    @property
    def name(self) -> str:
        return self.path[-1] if self.path else ""

    @property
    def size(self) -> int:
        return len(self.fields)

    @property
    def children(self) -> tuple[str, ...]:
        return tuple(f.child for f in self.fields if f.child)


@dataclass(slots=True)
class Forest:
    """Every sub-module of one unit, plus what to tell the unit's own block about them."""

    modules: list[SubModule] = field(default_factory=list)  # children before parents
    by_slot: dict[int, SubModule] = field(default_factory=dict)
    by_ea: dict[int, SubModule] = field(default_factory=dict)
    slot_hints: dict[int, list[Hint]] = field(default_factory=dict)  # extra hints per slot
    slot_types: dict[int, str] = field(default_factory=dict)  # slot -> struct name (pointer)

    def get(self, type_name: str) -> SubModule | None:
        return next((m for m in self.modules if m.type_name == type_name), None)

    @property
    def roots(self) -> list[SubModule]:
        child = {c for m in self.modules for c in m.children}
        return [m for m in self.modules if m.type_name not in child]


def sub_type_name(unit: str, path: Sequence[str], reserved: frozenset[str] = frozenset()) -> str:
    """``OCamlModule_<Unit>__<A>__<B>`` (contract C6 prefix, one component per nesting level).

    Unit names may contain ``__`` themselves (dune: ``Lib__Foo``): a name that is the module block
    struct of another unit (``reserved``: ``OCamlModule_Lib__Foo``) gets a ``_`` suffix, so a
    sub-module ``Foo`` of ``Lib`` never replaces the struct of the unit ``Lib__Foo``."""
    name = TYPE_PREFIX + SEP.join((unit, *path))
    while name in reserved:
        name += "_"
    return name


# --------------------------------------------------------------------------- building


@dataclass(slots=True)
class _W:
    """A word of a block under construction."""

    index: int
    kind: str = K_UNKNOWN  # K_*
    hints: list[Hint] = field(default_factory=list)  # symbol/exception evidence
    slot: int | None = None  # module slot this word copies
    child: _Node | None = None
    value: int | None = None
    foreign: bool = False  # hints are closure symbols of another unit


@dataclass(slots=True)
class _Node:
    key: tuple  # ("slot", i) | ("ea", a) | ("fn", call_ea)
    origin: str
    words: list[_W] = field(default_factory=list)
    slot: int | None = None
    ea: int | None = None
    alloc_ea: int | None = None  # allocating call (scope of the block = its parent's path)
    call_ea: int | None = None
    functor: str = ""
    functor_unit: str = ""
    parent: _Node | None = None
    depth: int = 0
    cands: list[tuple[str, ...]] = field(default_factory=list)
    name: str | None = None
    name_source: str = ""
    seg: str = ""  # final component used in type names
    codes: list[int] = field(default_factory=list)  # code addresses of closure words


class _Builder:
    def __init__(
        self,
        unit: str,
        nfields: int,
        infos: Mapping[int, ValueInfo],
        reader: MemoryReader,
        names: Mapping[int, str],
        scopes: Scopes,
        prefer_sep: str | None,
        functors: Mapping[int, FunctorShape],
        call_targets: Mapping[int, int],
        functor_names: frozenset[str],
        foreign_name: Callable[[int], str | None] | None,
    ) -> None:
        self.unit = unit
        self.n = nfields
        self.infos = infos
        self.reader = reader
        self.names = names
        self.scopes = scopes
        self.sep = prefer_sep
        self.functors = functors
        self.call_targets = call_targets
        self.functor_names = functor_names
        self.foreign_name = foreign_name
        self.by_slot: dict[int, _Node] = {}
        self.by_ea: dict[int, _Node] = {}
        self.by_call: dict[int, _Node] = {}
        self.referenced: set[tuple] = set()
        self.like: dict[int, bool] = {}

    # ---- helpers

    def sym(self, ea: int) -> str:
        return self.names.get(ea, "") or _safe_name(self.reader, ea)

    def _hints_of_info(self, info: ValueInfo, index: int) -> list[Hint]:
        return [Hint(index, h.kind, h.text) for h in info.hints]

    # ---- candidate tests (non-flambda: allocated block whose words copy later slots)

    def _alloc_candidate(self, slot: int, info: ValueInfo) -> bool:
        if info.origin != "alloc" or info.tag != 0 or not info.words:
            return False
        flds = [w.a for w in info.words if w.kind == "fld"]
        return bool(flds) and all(j > slot for j in flds)

    # ---- nodes

    def node_for_slot(self, slot: int, depth: int, parent: _Node | None) -> _Node | None:
        if slot in self.by_slot:
            return self.by_slot[slot]
        info = self.infos.get(slot)
        if info is None or depth > MAX_DEPTH:
            return None
        node: _Node | None = None
        if self._alloc_candidate(slot, info):
            node = _Node(("slot", slot), "alloc", slot=slot, alloc_ea=info.origin_ea, parent=parent, depth=depth)
            self.by_slot[slot] = node
            for w in info.words:
                node.words.append(self._word_from_slot_word(w, len(node.words), slot, node, depth))
        elif info.origin == "call" and info.origin_ea in self.call_targets:
            shape = self.functors.get(info.origin_ea)
            if shape is not None:
                node = self._functor_node(info.origin_ea, info.callee, shape, slot, parent, depth)
                self.by_slot[slot] = node
        elif info.origin == "static" and info.kind == K_BLOCK and info.value is not None:
            node = self.node_for_static(info.value, depth, parent, slot)
            if node is not None:
                self.by_slot[slot] = node
        return node

    def _word_from_slot_word(self, w: Word, index: int, slot: int, node: _Node, depth: int) -> _W:
        out = _W(index)
        if w.kind == "imm":
            out.kind = K_INT
        elif w.kind == "fld":
            out.slot = w.a
            self._fill_from_slot(out, w.a, node, depth)
        elif w.kind == "ldf":
            res = self._resolve_ldf(w.a, w.b, depth)
            if res is not None:
                out.slot = None
                out.kind, out.hints, out.child, out.value, out.foreign = (
                    res.kind, [Hint(index, h.kind, h.text) for h in res.hints], res.child,
                    res.value, res.foreign,
                )  # fmt: skip
        elif w.kind == "addr":
            self._fill_from_address(out, w.a, node, depth)
        return out

    def _fill_from_slot(self, out: _W, j: int, parent: _Node, depth: int) -> None:
        """The word copies module slot ``j``: its closure/exception symbol, or a sub-module."""
        info = self.infos.get(j)
        if info is None:
            return
        child = self.node_for_slot(j, depth + 1, parent)
        if child is not None:
            out.kind, out.child = K_BLOCK, child
            if child.parent is None:
                child.parent = parent
            self.referenced.add(child.key)
            return
        out.kind = info.kind
        out.value = info.value
        out.hints = self._hints_of_info(info, out.index)
        if info.kind == K_CLOSURE and info.code is not None:
            parent.codes.append(info.code)
        if info.origin == "fieldword":
            res = self._resolve_ldf(info.refs[0], info.size or 0, depth)
            if res is not None:
                out.kind, out.child, out.value, out.foreign = res.kind, res.child, res.value, res.foreign
                out.hints = [Hint(out.index, h.kind, h.text) for h in res.hints]

    def _resolve_ldf(self, slot: int, k: int, depth: int) -> _W | None:
        """Word ``k`` of the block held in slot ``slot`` (an ``include`` copies it): that word."""
        node = self.node_for_slot(slot, depth + 1, None)
        if node is None or not 0 <= k < len(node.words):
            return None
        return node.words[k]

    def _fill_from_address(self, out: _W, ea: int, node: _Node, depth: int) -> None:
        info = describe_static_value(self.reader, out.index, ea, self.names)
        if info.kind == K_CLOSURE:
            out.kind, out.value = K_CLOSURE, ea
            out.hints = self._hints_of_info(info, out.index)
            if info.code is not None:
                node.codes.append(info.code)
            out.foreign = self._is_foreign(info)
        elif info.kind == K_BLOCK and info.tag == 0:
            child = self.node_for_static(ea, depth + 1, node, None)
            if child is not None:
                out.kind, out.child = K_BLOCK, child
                self.referenced.add(child.key)
            else:
                out.kind, out.value = K_BLOCK, ea
        else:
            out.kind, out.value = info.kind, ea
            out.hints = self._hints_of_info(info, out.index)

    def _is_foreign(self, info: ValueInfo) -> bool:
        for h in info.hints:
            if h.kind == "symbol":
                sym = parse_symbol(h.text, prefer_sep=self.sep)
                if sym.unit and sym.unit != self.unit:
                    return True
        return False

    # ---- flambda static blocks

    def _static_like(self, ea: int, depth: int, seen: frozenset[int] = frozenset()) -> bool:
        """A tag-0 static block with closures or module-like children (not a plain tuple)."""
        if ea in self.like:
            return self.like[ea]
        if ea in seen or depth > MAX_DEPTH:
            return False
        ws = self.reader.word_size
        try:
            h = read_header(self.reader, ea)
        except (CamleonAnalysisError, ValueError):
            return False
        if h.tag != 0 or not 0 < h.wosize <= 4096:
            self.like[ea] = False
            return False
        ok = False
        for k in range(h.wosize):
            try:
                w = self.reader.word(ea + k * ws)
            except CamleonAnalysisError:
                break
            if w == 0 or w & 1:
                continue
            info = describe_static_value(self.reader, k, w, self.names)
            if info.kind == K_CLOSURE or (
                info.kind == K_BLOCK and info.tag == 0 and self._static_like(w, depth + 1, seen | {ea})
            ):
                ok = True
                break
        self.like[ea] = ok
        return ok

    def node_for_static(
        self, ea: int, depth: int, parent: _Node | None, slot: int | None
    ) -> _Node | None:
        if ea in self.by_ea:
            return self.by_ea[ea]
        if depth > MAX_DEPTH or not self._static_like(ea, depth):
            return None
        node = _Node(("ea", ea), "static", slot=slot, ea=ea, parent=parent, depth=depth)
        self.by_ea[ea] = node
        ws = self.reader.word_size
        size = read_header(self.reader, ea).wosize
        for k in range(size):
            out = _W(k)
            try:
                w = self.reader.word(ea + k * ws)
            except CamleonAnalysisError:
                node.words.append(out)
                continue
            if w & 1:
                out.kind = K_INT
            elif w:
                self._fill_from_address(out, w, node, depth)
            node.words.append(out)
        return node

    # ---- functor results

    def _functor_node(
        self, call_ea: int, callee: str, shape: FunctorShape, slot: int | None,
        parent: _Node | None, depth: int,
    ) -> _Node:  # fmt: skip
        sym = parse_symbol(callee, prefer_sep=self.sep)
        node = _Node(
            ("fn", call_ea), "functor", slot=slot, call_ea=call_ea, functor=callee,
            functor_unit=sym.unit or "", alloc_ea=shape.alloc_ea, parent=parent, depth=depth,
        )  # fmt: skip
        self.by_call[call_ea] = node
        for k, fw in enumerate(shape.words):
            out = _W(k)
            if fw.kind == W_CLOSURE:
                out.kind = K_CLOSURE
                code = fw.code
                if code is not None:
                    raw = self.sym(code)
                    if raw:
                        out.hints.append(Hint(k, "symbol", raw))
                if fw.addr is not None:
                    raw = self.sym(fw.addr)
                    if raw:
                        out.hints.insert(0, Hint(k, "symbol", raw))
                    out.value = fw.addr
            elif fw.kind == W_IMM:
                out.kind = K_INT
            elif fw.kind == W_STATIC and fw.addr is not None:
                self._fill_from_address(out, fw.addr, node, depth)
            elif fw.kind == W_BLOCK:
                out.kind = K_BLOCK
            node.words.append(out)
        return node


def _safe_name(reader: MemoryReader, ea: int) -> str:
    try:
        return reader.name(ea)
    except CamleonAnalysisError:
        return ""


# --------------------------------------------------------------------------- naming


def _evidence(b: _Builder, roots: list[_Node]) -> None:
    """Scope evidence -> candidate paths per node (checked against the nesting depth)."""
    sc = b.scopes

    def add(node: _Node, path: tuple[str, ...]) -> None:
        # a path of length ``depth`` names the node and every ancestor on the way
        n: _Node | None = node
        p = path
        while n is not None and p:
            if len(p) == n.depth:
                n.cands.append(p)
            n = n.parent
            p = p[:-1]

    seen: set[int] = set()

    def walk(node: _Node) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        if node.origin == "functor":
            if node.call_ea is not None and node.call_ea in sc.call:
                add(node, sc.call[node.call_ea])
        else:
            for code in node.codes:
                p = sc.func.get(code)
                if p and p[-1] not in b.functor_names:
                    add(node, p)
            for w in node.words:
                c = w.child
                if c is None:
                    continue
                if c.alloc_ea is not None and c.alloc_ea in sc.alloc and c.origin == "alloc":
                    p = sc.alloc[c.alloc_ea]  # the block of ``c`` was built in its parent's scope
                    if p:
                        add(node, p)
                walk(c)

    for r in roots:
        walk(r)
    for node in _all_nodes(roots):
        paths = {p for p in node.cands if len(p) == node.depth}
        if len(paths) == 1:
            node.name = next(iter(paths))[-1]
            node.name_source = S_SCOPE


def _all_nodes(roots: Sequence[_Node]) -> list[_Node]:
    out: list[_Node] = []
    seen: set[int] = set()

    def walk(n: _Node) -> None:
        if id(n) in seen:
            return
        seen.add(id(n))
        for w in n.words:
            if w.child is not None:
                walk(w.child)
        out.append(n)  # children first

    for r in roots:
        walk(r)
    return out


def _word_hints(b: _Builder, node: _Node) -> list[Hint]:
    """Evidence for the member names of ``node`` (symbols, children's names)."""
    out: list[Hint] = []
    foreign_unit_count: dict[str, int] = {}
    for w in node.words:
        if w.foreign:
            for h in w.hints:
                if h.kind == "symbol":
                    u = parse_symbol(h.text, prefer_sep=b.sep).unit or ""
                    foreign_unit_count[u] = foreign_unit_count.get(u, 0) + 1
    for w in node.words:
        if w.child is not None:
            if w.child.name:
                out.append(Hint(w.index, H_SCOPE, w.child.name))
            continue
        if w.foreign:
            for h in w.hints:
                if h.kind != "symbol":
                    continue
                u = parse_symbol(h.text, prefer_sep=b.sep).unit or ""
                if node.origin == "functor" or foreign_unit_count.get(u, 0) >= _FOREIGN_MIN:
                    out.append(Hint(w.index, "foreign", h.text))
            continue
        out.extend(Hint(w.index, h.kind, h.text) for h in w.hints)
    return out


def _name_members(b: _Builder, node: _Node, keep: Mapping[str, str] | None = None) -> list[ModuleField]:
    """Unique member names of ``node``; foreign/scope hints are resolved here."""
    hints = _word_hints(b, node)
    plain: list[Hint] = []
    extra: dict[int, tuple[str, str]] = {}
    for h in hints:
        if h.kind == H_SCOPE:
            clean = sanitize_field_name(h.text)
            if clean:
                extra.setdefault(h.index, (clean, S_SCOPE))
        elif h.kind == "foreign":
            sym = parse_symbol(h.text, prefer_sep=b.sep)
            raw = binding_name_from_symbol(h.text, sym.unit or "", prefer_sep=b.sep)
            clean = sanitize_field_name(raw) if raw else ""
            if clean:
                extra.setdefault(h.index, (clean, S_FOREIGN))
        else:
            plain.append(h)
    if node.origin == "functor" and node.functor_unit:
        # the closures of a functor body belong to the functor's unit, not to this one
        unit = node.functor_unit
    else:
        unit = b.unit
    fields = name_fields(unit, len(node.words), plain, prefer_sep=b.sep)
    # scope/foreign names win only where the symbol evidence gave nothing
    used = {f.name for f in fields if f.recovered}
    out: list[ModuleField] = []
    for f in fields:
        if not f.recovered and f.index in extra:
            name, src = extra[f.index]
            base, n = name, 1
            while name in used:
                n += 1
                name = f"{base}_{f.index}" if n == 2 else f"{name}_"
            used.add(name)
            f = ModuleField(f.index, name, src, f.kind, f.value)
        out.append(f)
    return out


def _foreign_closure_hints(b: _Builder, node: _Node) -> None:
    """Mark the words of ``node`` whose closure symbol belongs to another unit."""
    for w in node.words:
        if w.kind == K_CLOSURE and not w.foreign:
            for h in w.hints:
                if h.kind == "symbol":
                    sym = parse_symbol(h.text, prefer_sep=b.sep)
                    if sym.unit and sym.unit != b.unit and node.origin != "functor":
                        w.foreign = True


# --------------------------------------------------------------------------- public driver


def build_forest(
    unit: str,
    nfields: int,
    infos: Mapping[int, ValueInfo],
    reader: MemoryReader,
    names: Mapping[int, str] | None = None,
    *,
    scopes: Scopes | None = None,
    prefer_sep: str | None = None,
    functors: Mapping[int, FunctorShape] | None = None,
    call_targets: Mapping[int, int] | None = None,
    functor_names: frozenset[str] = frozenset(),
    reserved: frozenset[str] = frozenset(),
) -> Forest:
    """Sub-modules of ``unit`` from the per-slot values ``infos`` (WP1.5 sim + image).

    ``functors``: ``call ea -> FunctorShape`` of the functor called there (the caller analysed the
    callee); ``call_targets``: ``call ea -> callee address``; ``functor_names``: binding names that
    are functors of this unit (a function scope with such a name is a functor *body*, not the
    module of the block that holds its closures); ``reserved``: struct names that must not be
    used (the module block structs of the program's units).
    """
    names = names or {}
    b = _Builder(
        unit, nfields, infos, reader, names, scopes or Scopes(), prefer_sep,
        functors or {}, call_targets or {}, functor_names, None,
    )  # fmt: skip
    forest = Forest()
    # 1. every slot that holds a sub-module block builds its node (children are memoised)
    for slot in range(nfields):
        if slot in b.by_slot:
            continue
        info = infos.get(slot)
        if info is None:
            continue
        b.node_for_slot(slot, 1, None)
    for slot, node in list(b.by_slot.items()):
        node.slot = slot if node.slot is None else node.slot
    roots = [n for n in b.by_slot.values() if n.key not in b.referenced]
    for n in _all_nodes(roots):
        _foreign_closure_hints(b, n)
    # depth = nesting level below the unit block (roots: 1)
    _assign_depth(roots)
    # 2. scope evidence names the blocks, 3. members and type names
    _evidence(b, roots)
    taken_roots: set[str] = set()
    for r in roots:
        seg = r.name or fallback_name(r.slot if r.slot is not None else 0)
        while seg in taken_roots:
            seg += "_"
        taken_roots.add(seg)
        r.seg = seg
    members: dict[int, list[ModuleField]] = {}
    ordered = _all_nodes(roots)
    for node in ordered:
        members[id(node)] = _name_members(b, node)
    # type names, top-down
    paths: dict[int, tuple[str, ...]] = {}

    def assign(node: _Node, prefix: tuple[str, ...]) -> None:
        if id(node) in paths:
            return
        path = (*prefix, node.seg)
        paths[id(node)] = path
        for w, mf in zip(node.words, members[id(node)], strict=False):
            if w.child is not None and id(w.child) not in paths:
                w.child.seg = mf.name
                assign(w.child, path)

    for r in roots:
        assign(r, ())
    made: dict[int, SubModule] = {}
    for node in ordered:
        path = paths.get(id(node))
        if path is None:
            continue
        tname = sub_type_name(unit, path, reserved)
        fields_out: list[SubField] = []
        for w, mf in zip(node.words, members[id(node)], strict=False):
            child_t = None
            if w.child is not None and id(w.child) in paths:
                child_t = sub_type_name(unit, paths[id(w.child)], reserved)
            fields_out.append(
                SubField(w.index, mf.name, mf.source, K_BLOCK if child_t else w.kind, child_t, w.value)
            )
        sm = SubModule(
            tname, path, bool(node.name), node.origin, tuple(fields_out), node.slot, node.ea,
            node.functor, node.functor_unit, node.call_ea,
        )  # fmt: skip
        made[id(node)] = sm
        forest.modules.append(sm)
        if node.slot is not None:
            forest.by_slot[node.slot] = sm
            forest.slot_types[node.slot] = tname
            if node.name:
                forest.slot_hints.setdefault(node.slot, []).append(
                    Hint(node.slot, H_SCOPE, node.name)
                )
        if node.ea is not None:
            forest.by_ea[node.ea] = sm
    # slots that are copies of a member (include): name them like the member
    for slot, info in infos.items():
        if info.origin == "fieldword" and slot not in forest.by_slot:
            res = b._resolve_ldf(info.refs[0], info.size or 0, 1)
            if res is not None and res.kind == K_CLOSURE and not res.foreign:
                forest.slot_hints.setdefault(slot, []).extend(
                    Hint(slot, h.kind, h.text) for h in res.hints
                )
    return forest


def _assign_depth(roots: Sequence[_Node]) -> None:
    def walk(n: _Node, d: int, seen: set[int]) -> None:
        if id(n) in seen:
            return
        seen.add(id(n))
        n.depth = d
        for w in n.words:
            if w.child is not None:
                if w.child.parent is None or w.child.parent is not n:
                    w.child.parent = n if w.child.parent is None else w.child.parent
                walk(w.child, d + 1, seen)

    for r in roots:
        r.parent = None
        walk(r, 1, set())


# --------------------------------------------------------------------------- functor arguments


@dataclass(frozen=True, slots=True)
class ArgSite:
    """The argument module at one application site: a label and one name per word."""

    label: str  # "A", "Int", "<call 0x..>"
    names: tuple[str | None, ...]  # member names, ``None`` where the argument gave none
    where: int | None = None  # address of the call


@dataclass(frozen=True, slots=True)
class ArgDecision:
    """Typing decision for parameter ``param`` of a functor."""

    param: int
    agree: bool
    names: tuple[str, ...] = ()  # member names (``field_<i>`` for the unnamed ones)
    sites: tuple[str, ...] = ()  # labels of the sites that were looked at
    reason: str = ""  # why not (``sizes differ``, ``f / g at word 1``...)

    @property
    def size(self) -> int:
        return len(self.names)


def decide_arg(param: int, sites: Sequence[ArgSite]) -> ArgDecision | None:
    """One struct for every application site of a functor parameter, or why not.

    All sites must have the same number of words and may not give two different names to the
    same word (a site that gives none does not disagree). ``None`` when there are no sites.
    """
    if not sites:
        return None
    labels = tuple(s.label for s in sites)
    sizes = {len(s.names) for s in sites}
    if len(sizes) != 1:
        return ArgDecision(param, False, (), labels, "sizes differ: " + ", ".join(
            f"{s.label}={len(s.names)}" for s in sites
        ))  # fmt: skip
    (size,) = sizes
    out: list[str] = []
    clash: list[str] = []
    for i in range(size):
        seen = {s.names[i] for s in sites if s.names[i]}
        if len(seen) > 1:
            clash.append(f"word {i}: " + " / ".join(sorted(seen)))
            out.append(fallback_name(i))
        elif seen:
            out.append(next(iter(seen)))
        else:
            out.append(fallback_name(i))
    if clash:
        return ArgDecision(param, False, tuple(out), labels, "; ".join(clash))
    return ArgDecision(param, True, tuple(dedupe(out)), labels)


def dedupe(names: Sequence[str]) -> list[str]:
    """Make member names unique (``f``, ``f_1``) keeping order."""
    used: set[str] = set()
    out: list[str] = []
    for i, n in enumerate(names):
        cand = n
        while cand in used:
            cand = f"{n}_{i}" if cand == n else cand + "_"
        used.add(cand)
        out.append(cand)
    return out


def arg_type_name(unit: str, functor: str, param: int, reserved: frozenset[str] = frozenset()) -> str:
    """``OCamlModule_<Unit>__<Functor>__arg<p>`` of parameter ``p`` of ``functor`` of ``unit``."""
    return sub_type_name(unit, (functor, f"arg{param}"), reserved)


__all__ = [
    "ArgDecision", "ArgSite", "Forest", "S_FOREIGN", "S_SCOPE", "SEP", "Scopes", "SubField",
    "SubModule", "arg_type_name", "build_forest", "decide_arg", "dedupe", "function_module_path",
    "split_defname", "sub_type_name",
]  # fmt: skip
