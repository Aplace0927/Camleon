"""Initialisation view of a compilation unit (WP3.5). Pure: no ``ida_*`` (contract C1).

``camlFoo.entry`` (``camlFoo__entry`` on 5.0) runs the unit's top-level code once, in link
order, called by ``caml_program``: it fills the module block ``camlFoo`` (closures, exception
constructors, results of top-level computations such as ``let cell = ref []``, functor
applications) and executes the ``let () = ...`` side effects. This module separates that
"loading" part from the logic: :func:`build_unit_init` turns the WP1.5 field list
(:class:`~src.core.modblock.ModuleField`) plus the trace of the entry simulation
(:class:`~src.core.modblock.EntryTrace`: store site per field, every call) into a
:class:`UnitInit`, and :func:`render_unit` prints the summary::

    S03_exn  (camlS03_exn.entry @ 0x4012A0, called 5th by caml_program)
      [0] My_error  exception  (alloc'd in entry)
      [2] risky     closure    -> camlS03_exn.risky_276 (arity 1)
      [5] field_5   computed   block tag 0, 1 word(s) (alloc'd in entry)
      side effects (9 calls):
        0x401310  S03_exn.push                  [local]

Kinds: ``closure``, ``exception``, ``constant``, ``string``, ``computed`` (call result or
inline-allocated block), ``submodule`` (inline-allocated block re-exporting this module's own
fields: ``module A = struct ... end``), ``functor_app`` (result of a call to a function whose
binding name is capitalised: ``Make``), ``unknown``.

Ref: asmcomp/cmm_helpers.ml (entry_point, module block initialisation), asmcomp/asmlink.ml
(caml_program), docs/02-ocaml5-amd64-abi.md sections 5, 6.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.core import abi
from src.core.mangling import SymKind, parse_symbol
from src.core.memory import MemoryReader
from src.core.staticval import render_static
from src.core.stdlib_kb import format_name
from src.core.modblock import (
    K_BLOCK,
    K_CLOSURE,
    K_EXCEPTION,
    K_INT,
    K_STRING,
    K_UNKNOWN,
    EntryTrace,
    ModuleField,
    ValueInfo,
    describe_static_value,
    read_ocaml_string,
)

SCHEMA = 1

# Field kinds
F_CLOSURE = "closure"
F_EXCEPTION = "exception"
F_CONSTANT = "constant"
F_STRING = "string"
F_COMPUTED = "computed"
F_SUBMODULE = "submodule"
F_FUNCTOR_APP = "functor_app"
F_UNKNOWN = "unknown"
FIELD_KINDS = (
    F_CLOSURE, F_EXCEPTION, F_CONSTANT, F_STRING, F_COMPUTED, F_SUBMODULE, F_FUNCTOR_APP, F_UNKNOWN,
)  # fmt: skip

# Where the value of a field was seen
SRC_STATIC = "static"  # in the image of the module block (flambda, constants)
SRC_ENTRY = "entry"  # stored by camlFoo.entry
SRC_NONE = "none"

# Call kinds
C_LOCAL = "local"  # a function of this unit
C_UNIT = "other_unit"  # a function of another unit (Stdlib, a dependency)
C_APPLY = "apply"  # caml_applyN / caml_curryN: call of a closure value
C_INDIRECT = "indirect"  # call *reg
C_EXTERNAL = "external"  # C primitive (caml_ml_output, caml_register_named_value, ...)
CALL_KINDS = (C_LOCAL, C_UNIT, C_APPLY, C_INDIRECT, C_EXTERNAL)

# Runtime helpers emitted by ocamlopt for allocation / write barrier / exception plumbing: they
# are how the entry is *built*, not what it *does*. Ref: asmcomp/amd64/emit.mlp (emit_instr
# Ialloc / Iextcall / bound errors), runtime/amd64.S, cmm_helpers.ml (extension constructors
# call caml_fresh_oo_id), translcore.ml (method lookup: caml_get_public_method).
_NOISE = frozenset({
    "caml_initialize", "caml_modify", "caml_call_gc", "caml_c_call", "caml_fresh_oo_id",
    "caml_call_realloc_stack", "caml_ml_array_bound_error", "caml_reraise_exn", "caml_raise_exn",
    "caml_raise_exception", "caml_get_public_method", "caml_obj_tag", "caml_garbage_collection",
    "caml_alloc_small_dispatch", "caml_exception_pointer", "caml_array_bound_error",
})  # fmt: skip
_NOISE_RE = re.compile(r"^caml_(alloc\d*|allocN|alloc_shr|curry\d+.*)$")
_APPLY_RE = re.compile(r"^caml_(apply\d+|curry\d+.*|tuplify\d+)$")
_MAX_STR = 40


def is_noise_call(name: str) -> bool:
    n = name.removesuffix("@PLT").removeprefix(".").removeprefix("j_")
    return n in _NOISE or bool(_NOISE_RE.match(n))


# --------------------------------------------------------------------------- model


@dataclass(frozen=True, slots=True)
class InitField:
    """One module-block field as seen by the initialiser."""

    index: int
    name: str  # recovered binding name or ``field_<i>``
    kind: str  # F_* constant
    source: str  # SRC_* constant
    store_ea: int | None  # the store in ``entry`` (``call caml_initialize`` / direct ``mov``)
    value_desc: str  # text after the kind in the summary
    value: int | None = None  # address of the static value, if any
    target: int | None = None  # closure: code address; call result: callee address
    named: bool = False  # name recovered (not the ``field_<i>`` fallback)


@dataclass(frozen=True, slots=True)
class Call:
    """A call executed by the entry that is not allocation/write-barrier plumbing."""

    ea: int
    callee_name: str  # raw symbol ("" for an indirect call)
    kind: str  # C_* constant
    target: int | None = None


@dataclass(frozen=True, slots=True)
class UnitInit:
    unit: str
    entry_ea: int
    order: int | None  # 0-based position in caml_program
    fields: tuple[InitField, ...]
    side_effects: tuple[Call, ...]
    module_ea: int | None = None

    @property
    def named_fields(self) -> int:
        return sum(1 for f in self.fields if f.named)

    def to_json(self) -> dict[str, Any]:
        return {
            "unit": self.unit,
            "entry": self.entry_ea,
            "order": self.order,
            "module": self.module_ea,
            "fields": [
                [f.index, f.name, f.kind, f.source, f.store_ea, f.value_desc, f.value, f.target,
                 f.named]
                for f in self.fields
            ],  # fmt: skip
            "calls": [[c.ea, c.callee_name, c.kind, c.target] for c in self.side_effects],
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> UnitInit:
        return cls(
            unit=d["unit"],
            entry_ea=d["entry"],
            order=d.get("order"),
            module_ea=d.get("module"),
            fields=tuple(InitField(*row) for row in d["fields"]),
            side_effects=tuple(Call(*row) for row in d["calls"]),
        )


# --------------------------------------------------------------------------- names


def pretty_symbol(raw: str, prefer_sep: str | None = None) -> str:
    """``camlStdlib.print_endline_369`` -> ``Stdlib.print_endline``; other names unchanged."""
    if not raw:
        return raw
    sym = parse_symbol(raw, prefer_sep=prefer_sep)
    if sym.unit and sym.name and sym.kind in (
        SymKind.FUNCTION, SymKind.FLAMBDA_CLOSURE, SymKind.FLAMBDA_CONST
    ):  # fmt: skip
        return f"{sym.unit}.{format_name(sym.name)}"  # S1: ``Stdlib.( ^ )``, not ``Stdlib.^``
    return raw.removesuffix("@PLT")


def binding_of(raw: str, prefer_sep: str | None = None) -> tuple[str | None, str | None]:
    """``(unit, binding name)`` of a function symbol, ``(None, None)`` if it is not one."""
    sym = parse_symbol(raw, prefer_sep=prefer_sep)
    if sym.kind in (SymKind.FUNCTION, SymKind.FLAMBDA_CLOSURE, SymKind.FLAMBDA_CONST):
        return sym.unit, sym.name
    return None, None


def is_functor_symbol(raw: str, prefer_sep: str | None = None) -> bool:
    """Functor bodies are bindings with a capitalised name (``camlS04_modules.Make_282``)."""
    _unit, name = binding_of(raw, prefer_sep)
    return bool(name) and name[0].isupper()


def classify_call(
    callee: str, unit: str, *, indirect: bool = False, prefer_sep: str | None = None
) -> str:
    """Call kind (``C_*``) of a call to the symbol ``callee`` made by ``unit``'s entry."""
    callee = callee.removesuffix("@PLT")
    if indirect or not callee:
        return C_INDIRECT
    n = callee.removeprefix(".").removeprefix("j_")
    if _APPLY_RE.match(n):
        return C_APPLY
    cu, _name = binding_of(callee, prefer_sep)
    if cu is not None:
        return C_LOCAL if cu == unit else C_UNIT
    return C_EXTERNAL


def submodule_desc(type_name: str, names: Sequence[str], limit: int = 110) -> str:
    """``struct OCamlModule_U__Outer { field_0, twice, Inner, use }`` (shortened)."""
    body = ", ".join(names)
    text = f"struct {type_name} {{ {body} }}"
    return text if len(text) <= limit else text[: limit - 4] + " ..."


def functor_app_desc(display: str, args: Sequence[str]) -> str:
    """``= Set.Make(Int)``: the functor and the labels of its argument modules."""
    return f"= {display}({', '.join(args) if args else '?'})"


def ordinal(n: int) -> str:
    """``1 -> 1st``, ``2 -> 2nd``, ``11 -> 11th``."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


# --------------------------------------------------------------------------- building


def _short(text: str) -> str:
    text = text.replace("\n", "\\n")
    return text if len(text) <= _MAX_STR else text[: _MAX_STR - 3] + "..."


def _classify_info(info: ValueInfo, prefer_sep: str | None) -> tuple[str, str]:
    """``(kind, description)`` of a described value (descriptions without sym lookups)."""
    k = info.kind
    if k == K_CLOSURE:
        return F_CLOSURE, ""
    if k == K_EXCEPTION:
        return F_EXCEPTION, "(alloc'd in entry)" if info.origin == "alloc" else "(static)"
    if k == K_STRING:
        return F_STRING, ""
    if k == K_INT:
        return F_CONSTANT, info.detail
    if k == K_BLOCK:
        if info.origin == "alloc":
            if info.tag == abi.Tag.CLOSURE:
                return F_COMPUTED, "closure allocated at run time (alloc'd in entry)"
            if info.tag == abi.Tag.LAZY:
                return F_COMPUTED, "lazy value (alloc'd in entry)"
            if info.refs:
                fields = ", ".join(str(r) for r in info.refs)
                return F_SUBMODULE, f"block of {info.size} word(s) holding field(s) {fields}"
            note = " - ref cell / 1-field record" if info.size == 1 and info.tag == 0 else ""
            return F_COMPUTED, f"{info.detail}{note} (alloc'd in entry)"
        return F_CONSTANT, f"static block tag {info.tag}, {info.size} word(s)"
    if info.origin == "call":
        if info.callee and is_functor_symbol(info.callee, prefer_sep):
            return F_FUNCTOR_APP, f"{pretty_symbol(info.callee, prefer_sep)}(...)"
        shown = pretty_symbol(info.callee, prefer_sep)
        if shown == "CamlinternalOO.make_class":
            return F_COMPUTED, f"class definition ({shown})"
        return F_COMPUTED, f"result of {shown}" if shown else info.detail
    if info.origin == "field":
        return F_COMPUTED, f"copy of field {info.refs[0]}" if info.refs else info.detail
    return F_UNKNOWN, ""


def build_unit_init(
    unit: str,
    entry_ea: int,
    order: int | None,
    module_fields: Sequence[ModuleField],
    trace: EntryTrace,
    reader: MemoryReader,
    names: Mapping[int, str] | None = None,
    *,
    module_ea: int | None = None,
    prefer_sep: str | None = None,
    overrides: Mapping[int, tuple[str, str]] | None = None,
) -> UnitInit:
    """Combine WP1.5 field names/kinds with the entry trace into a :class:`UnitInit`.

    ``names`` maps addresses to symbols (as for :func:`describe_static_value`); symbols of
    code/closures are looked up there first, then through ``reader.name``.
    ``overrides`` (Phase 2 / S4): ``field index -> (kind, description)`` for the fields that are
    sub-modules (``submodule``: ``struct OCamlModule_U__M { a, b }``) or functor applications
    (``functor_app``: ``= Set.Make(Int)``), decided by :mod:`src.modules.submod`.
    """
    names = names or {}

    def sym(ea: int | None) -> str:
        if ea is None:
            return ""
        return names.get(ea) or reader.name(ea) or ""

    fields: list[InitField] = []
    produced_by_call: set[int] = set()
    for mf in module_fields:
        site = trace.stores.get(mf.index)
        info: ValueInfo | None = None
        source = SRC_NONE
        store_ea = site.ea if site is not None else None
        if site is not None and site.info.origin in ("call", "alloc", "field", "imm"):
            info, source = site.info, SRC_ENTRY
        elif mf.value is not None:
            info = describe_static_value(reader, mf.index, mf.value, names)
            source = SRC_ENTRY if site is not None else SRC_STATIC
        elif site is not None and site.info.kind != K_UNKNOWN:
            info, source = site.info, SRC_ENTRY
        elif module_ea is not None:  # an odd word in the image is an immediate
            try:
                w = reader.word(module_ea + mf.offset)
            except Exception:  # noqa: BLE001 - unreadable word: stay unknown
                w = 0
            if w & 1:
                info = ValueInfo(K_INT, origin="imm", detail=f"int {w >> 1}")
                source = SRC_STATIC
        kind, desc, target, value = F_UNKNOWN, "", None, mf.value
        if info is not None:
            kind, desc = _classify_info(info, prefer_sep)
            value = info.value if info.value is not None else value
            if info.origin == "call" and info.origin_ea is not None:
                produced_by_call.add(info.origin_ea)
                target = _callee_target(trace, info.origin_ea)
            if kind == F_CLOSURE:
                target = info.code
                code_name = sym(info.code) or (f"0x{info.code:X}" if info.code else "?")
                arity = info.arity
                tupled = " tupled" if arity is not None and arity < 0 else ""
                a = f" (arity {abs(arity)}{tupled})" if arity is not None else ""
                # stripped: the unit's first function shares its address with camlFoo.code_begin
                first = " (first function of the unit)" if code_name.endswith("code_begin") else ""
                desc = f"-> {code_name}{a}{first}"
            elif kind == F_CONSTANT and info.kind == K_BLOCK and info.origin == "static" and info.value is not None:
                # S9: the value itself, then what it was before (shape only)
                text = render_static(reader, info.value, names)
                if text:
                    desc = f"{text}  ({desc})"
            elif kind == F_STRING and info.value is not None:
                text = read_ocaml_string(reader, info.value)
                desc = f'"{_short(text)}"' if text is not None else "(string)"
        if overrides and mf.index in overrides:
            kind, desc = overrides[mf.index]
        fields.append(
            InitField(mf.index, mf.name, kind, source, store_ea, desc, value, target, mf.recovered)
        )
    calls: list[Call] = []
    for c in trace.calls:
        if is_noise_call(c.name) or c.ea in produced_by_call:
            continue
        kind = classify_call(c.name, unit, indirect=c.indirect, prefer_sep=prefer_sep)
        calls.append(Call(c.ea, c.name.removesuffix("@PLT"), kind, c.target))
    return UnitInit(unit, entry_ea, order, tuple(fields), tuple(calls), module_ea)


def _callee_target(trace: EntryTrace, call_ea: int) -> int | None:
    for c in trace.calls:
        if c.ea == call_ea:
            return c.target
    return None


# --------------------------------------------------------------------------- rendering


def _ea(ea: int | None) -> str:
    return f"0x{ea:X}" if ea is not None else "?"


def header_line(ui: UnitInit, total_units: int | None = None, entry_name: str = "") -> str:
    where = f"{entry_name or 'entry'} @ {_ea(ui.entry_ea)}"
    if ui.order is not None:
        called = f"called {ordinal(ui.order + 1)}"
        if total_units:
            called += f" of {total_units}"
        where += f", {called} by caml_program"
    return f"{ui.unit}  ({where})"


def render_fields(ui: UnitInit) -> list[str]:
    if not ui.fields:
        return ["  (no module fields)"]
    wi = len(str(ui.fields[-1].index))
    wn = max(len(f.name) for f in ui.fields)
    wk = max(len(f.kind) for f in ui.fields)
    return [
        f"  [{f.index:>{wi}}] {f.name:<{wn}}  {f.kind:<{wk}}  {f.value_desc}".rstrip()
        for f in ui.fields
    ]


def render_calls(ui: UnitInit, prefer_sep: str | None = None, with_ea: bool = True) -> list[str]:
    if not ui.side_effects:
        return ["  side effects: none"]
    out = [f"  side effects ({len(ui.side_effects)} calls):"]
    for c in ui.side_effects:
        name = pretty_symbol(c.callee_name, prefer_sep) or "<indirect call>"
        ea = f"{_ea(c.ea)}  " if with_ea else ""
        out.append(f"    {ea}{name}  [{c.kind}]")
    return out


def render_unit(
    ui: UnitInit,
    *,
    total_units: int | None = None,
    entry_name: str = "",
    prefer_sep: str | None = None,
    with_ea: bool = True,
) -> str:
    """The text summary of one unit (see the module docstring)."""
    lines = [header_line(ui, total_units, entry_name), *render_fields(ui)]
    lines += render_calls(ui, prefer_sep, with_ea)
    return "\n".join(lines)


# --------------------------------------------------------------------------- chooser rows

UNIT_COLUMNS = ("#", "Unit", "Fields named/total", "Side-effect calls", "Entry")
FIELD_COLUMNS = ("Idx", "Name", "Kind", "Value", "Store")
CALL_COLUMNS = ("Address", "Callee", "Kind")


def unit_cells(ui: UnitInit) -> list[str]:
    order = str(ui.order) if ui.order is not None else "-"
    return [
        order, ui.unit, f"{ui.named_fields}/{len(ui.fields)}", str(len(ui.side_effects)),
        _ea(ui.entry_ea),
    ]  # fmt: skip


def field_cells(f: InitField) -> list[str]:
    return [str(f.index), f.name, f.kind, f.value_desc, _ea(f.store_ea) if f.store_ea else ""]


def call_cells(c: Call, prefer_sep: str | None = None) -> list[str]:
    return [_ea(c.ea), pretty_symbol(c.callee_name, prefer_sep) or "<indirect call>", c.kind]


def sorted_units(inits: Sequence[UnitInit]) -> list[UnitInit]:
    """Link order (``caml_program`` order); units without an order last."""
    return sorted(inits, key=lambda u: (u.order is None, u.order or 0, u.unit))


def field_jump_targets(f: InitField) -> dict[str, int | None]:
    """Where Enter / the popup menu go for a field: the store site, the code, the value."""
    return {"store": f.store_ea, "code": f.target, "value": f.value}


# --------------------------------------------------------------------------- comments

COMMENT_MARKER = "[Camleon init]"
SITE_MARKER = "[Camleon init] "


def function_comment(ui: UnitInit, total_units: int | None = None, prefer_sep: str | None = None) -> str:
    """Repeatable comment for ``camlFoo.entry``; the first line starts with :data:`COMMENT_MARKER`."""
    body = render_unit(ui, total_units=total_units, prefer_sep=prefer_sep, with_ea=False)
    return f"{COMMENT_MARKER} {body}"


def site_comment(f: InitField) -> str:
    """Anterior comment at a field's store site: ``; [5] cell := computed: ...``."""
    desc = f"{f.kind}: {f.value_desc}" if f.value_desc else f.kind
    return f"{SITE_MARKER}[{f.index}] {f.name} := {desc}"


def is_ours(comment: str | None) -> bool:
    """True when ``comment`` was written by Camleon (safe to replace)."""
    return bool(comment) and (comment or "").startswith(COMMENT_MARKER)
