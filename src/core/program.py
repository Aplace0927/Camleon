"""Whole-program model: compilation units of an ocamlopt executable (pure, no IDA).

Ref: asmcomp/asmlink.ml ``make_startup_file`` and asmcomp/cmm_helpers.ml
``entry_point`` / ``global_table`` / ``segment_table`` / ``frame_table`` (OCaml 5.4.0),
runtime/startup_nat.c (reads ``caml_code_segments``), docs/02-ocaml5-amd64-abi.md section 6.

Layout of the link-time tables, with ``units`` = the N linked compilation units in link
order (the order ``caml_program`` calls their ``entry`` functions):

* ``caml_data_segments``: ``(data_begin, data_end)`` pairs for ``[_startup, units...]``,
  terminated by a zero word.
* ``caml_code_segments``: pairs for ``[_startup, units...]``; with ``-function-sections`` an
  extra ``_hot`` pair is prepended. Aligned from the END of the table.
* ``caml_globals``: ``camlX.gc_roots`` pointers for ``[units...]`` (no startup), zero-terminated.
* ``caml_frametable``: ``camlX.frametable`` pointers for ``[_startup, _system, units...]``.

``camlX.gc_roots`` is ``[&camlX, 0]``: its first word is the module block. The startup unit
(``caml_startup``/``camlStartup`` in IDA; unit name ``_startup``) starts with ``caml_program``.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.core.abi import Profile
from src.core.errors import CamleonAnalysisError
from src.core.mangling import SymKind, parse_symbol
from src.core.memory import MemoryReader

SCHEMA = 1
STARTUP_UNIT = "_startup"  # asmlink.ml: Compilenv.reset "_startup"
_MAX_TABLE_ENTRIES = 1 << 16  # sanity bound against a runaway read of a bad pointer
_UNIT_SEPS = (".", "__")

Range = tuple[int, int]


def is_stdlib_unit_name(name: str) -> bool:
    """``Stdlib``, ``Stdlib__X``, ``Camlinternal*``, ``Std_exit`` (the startup unit excluded)."""
    return name in ("Stdlib", "Std_exit") or name.startswith(("Stdlib__", "Camlinternal"))


class FuncClass(Enum):
    """WP3.3 classification of a function (see :func:`classify_function`)."""

    OCAML_USER = "ocaml_user"  # code of a non-stdlib compilation unit
    OCAML_STDLIB = "ocaml_stdlib"  # Stdlib*, Camlinternal*, Std_exit
    GENERATED_HELPER = "generated_helper"  # startup unit code, caml_curry*/apply*/tuplify*/send*
    RUNTIME_C = "runtime_c"  # libasmrun: C runtime + runtime/amd64.S entry points
    LIBC_OTHER = "libc_other"  # PLT, libc, crt, anything else


@dataclass(slots=True, frozen=True)
class Unit:
    """One compilation unit. Ranges are half-open ``[begin, end)``; ``(0, 0)`` = unknown."""

    name: str
    code: Range
    data: Range
    module_block: int | None = None  # ``camlX`` (first word of gc_roots)
    entry: int | None = None  # ``camlX.entry`` as called by caml_program
    frametable: int | None = None  # ``camlX.frametable``
    gc_roots: int | None = None  # ``camlX.gc_roots``
    order: int | None = None  # 0-based position in link / initialisation order

    @property
    def is_startup(self) -> bool:
        """The linker-generated startup unit (``caml_program``, ``caml_applyN``, ...)."""
        return self.name == STARTUP_UNIT

    @property
    def is_stdlib(self) -> bool:
        """Stdlib, Camlinternal*, Std_exit and the startup unit (not user code)."""
        return self.is_startup or is_stdlib_unit_name(self.name)

    def contains_code(self, ea: int) -> bool:
        return self.code[0] <= ea < self.code[1]

    def contains_data(self, ea: int) -> bool:
        return self.data[0] <= ea < self.data[1]

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "code": list(self.code),
            "data": list(self.data),
            "module_block": self.module_block,
            "entry": self.entry,
            "frametable": self.frametable,
            "gc_roots": self.gc_roots,
            "order": self.order,
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Unit:
        return cls(
            name=d["name"],
            code=(int(d["code"][0]), int(d["code"][1])),
            data=(int(d["data"][0]), int(d["data"][1])),
            module_block=d.get("module_block"),
            entry=d.get("entry"),
            frametable=d.get("frametable"),
            gc_roots=d.get("gc_roots"),
            order=d.get("order"),
        )


@dataclass(slots=True, frozen=True)
class ProgramModel:
    """All units of a program plus the runtime's own code ranges (C9: persisted as JSON)."""

    profile_name: str
    units: tuple[Unit, ...]
    runtime_ranges: tuple[Range, ...] = ()
    schema: int = SCHEMA
    # WP3.3: the executable code segment (``.text``) holding the units; ``(0, 0)`` = unknown
    # (models stored before WP3.3). Bounds the "runtime tail" in :func:`classify_function`.
    text_range: Range = (0, 0)
    _index: tuple[list[int], list[tuple[int, int]]] = field(
        init=False, repr=False, compare=False, default=([], [])
    )
    _code_index: tuple[list[int], list[tuple[int, int]]] = field(
        init=False, repr=False, compare=False, default=([], [])
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", self._build_index(code=True, data=True))
        object.__setattr__(self, "_code_index", self._build_index(code=True, data=False))

    def _build_index(self, code: bool, data: bool) -> tuple[list[int], list[tuple[int, int]]]:
        spans: list[tuple[int, int, int]] = []  # (begin, end, unit index)
        for i, u in enumerate(self.units):
            for use, (b, e) in ((code, u.code), (data, u.data)):
                if use and b < e:
                    spans.append((b, e, i))
        spans.sort()
        return [s[0] for s in spans], [(s[1], s[2]) for s in spans]

    def _lookup(self, index: tuple[list[int], list[tuple[int, int]]], ea: int) -> Unit | None:
        begins, rest = index
        i = bisect.bisect_right(begins, ea) - 1
        if i >= 0 and ea < rest[i][0]:
            return self.units[rest[i][1]]
        return None

    def unit_of(self, ea: int) -> Unit | None:
        """Unit whose code or data range contains ``ea`` (frametables are not included)."""
        return self._lookup(self._index, ea)

    def code_unit_of(self, ea: int) -> Unit | None:
        """Unit whose CODE range contains ``ea`` (the startup unit included)."""
        return self._lookup(self._code_index, ea)

    @property
    def ocaml_code_end(self) -> int:
        """End of the highest unit code range; libasmrun is linked after it (0 if unknown)."""
        return max((u.code[1] for u in self.units if u.code[0] < u.code[1]), default=0)

    def in_runtime_tail(self, ea: int) -> bool:
        """``ea`` is in the text after the last OCaml unit: libasmrun C code (positional guess).

        The linker places the program's objects in command-line order: crt1.o, the startup
        object, the units (stdlib.a members, user objects), then ``libasmrun.a`` members, then
        libc. With a dynamic libc nothing but libasmrun follows, so everything from the end of
        the last unit up to the end of ``.text`` is the C runtime. A statically linked libc
        would also land here (undetectable without names).
        """
        start = self.ocaml_code_end
        if not start or ea < start:
            return False
        return self.text_range[1] == 0 or ea < self.text_range[1]

    def is_runtime(self, ea: int) -> bool:
        """``ea`` belongs to libasmrun (``amd64.S`` code or the C runtime tail)."""
        return self.in_runtime(ea) or (self.code_unit_of(ea) is None and self.in_runtime_tail(ea))

    def class_of(self, ea: int, name: str = "") -> FuncClass:
        """:func:`classify_function` for the function at ``ea`` (``name`` optional)."""
        return classify_function(name, ea, self)

    def unit_named(self, name: str) -> Unit | None:
        for u in self.units:
            if u.name == name:
                return u
        return None

    def user_units(self) -> tuple[Unit, ...]:
        return tuple(u for u in self.units if not u.is_stdlib)

    def in_runtime(self, ea: int) -> bool:
        """``ea`` lies in a runtime-owned code range (``caml_system__code_begin..end``)."""
        return any(b <= ea < e for b, e in self.runtime_ranges)

    def init_order(self) -> tuple[Unit, ...]:
        """Units with a known order, sorted by it (startup excluded)."""
        return tuple(sorted((u for u in self.units if u.order is not None), key=lambda u: u.order or 0))

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "profile": self.profile_name,
            "units": [u.to_json() for u in self.units],
            "runtime_ranges": [list(r) for r in self.runtime_ranges],
            "text_range": list(self.text_range),
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> ProgramModel:
        schema = int(d.get("schema", 0))
        if schema != SCHEMA:
            raise CamleonAnalysisError(None, f"unsupported ProgramModel schema {schema}")
        return cls(
            profile_name=d["profile"],
            units=tuple(Unit.from_json(u) for u in d["units"]),
            runtime_ranges=tuple((int(b), int(e)) for b, e in d.get("runtime_ranges", [])),
            schema=schema,
            text_range=(int(tr[0]), int(tr[1])) if (tr := d.get("text_range")) else (0, 0),
        )


# ---------------------------------------------------------------------------
# Classification (WP3.3)
# ---------------------------------------------------------------------------


def _class_of_unit(u: Unit) -> FuncClass:
    if u.is_startup:  # caml_program, caml_applyN, caml_curryN..., caml_startup.code_begin
        return FuncClass.GENERATED_HELPER
    return FuncClass.OCAML_STDLIB if u.is_stdlib else FuncClass.OCAML_USER


def classify_function(name: str, ea: int, model: ProgramModel) -> FuncClass:
    """Classify a function. Unit code ranges first (so it works on stripped binaries), then
    names, then position.

    1. ``ea`` inside a unit's code range: startup unit -> helper, stdlib/user unit by name.
    2. Symbol name (when the binary has one): ``caml_curry/apply/tuplify/send*`` -> helper;
       ``camlUnit.f_N`` of a unit in the model -> that unit's class; other ``caml_*`` -> runtime.
    3. ``ea`` in ``caml_system__code_begin..end`` (amd64.S) or in the runtime tail
       (:meth:`ProgramModel.in_runtime_tail`) -> runtime_c.
    4. Everything else (PLT, crt, libc, unknown) -> libc_other.

    Without names, runtime vs libc is positional only (see ``in_runtime_tail``).
    """
    u = model.code_unit_of(ea)
    if u is not None:
        return _class_of_unit(u)
    if name == "main":  # runtime/main.c (linked in libasmrun); crt calls it, named binaries only
        return FuncClass.RUNTIME_C
    if name:
        sym = parse_symbol(name)
        if sym.kind is SymKind.GENERATED_HELPER:
            return FuncClass.GENERATED_HELPER
        if sym.kind is SymKind.RUNTIME:
            return FuncClass.RUNTIME_C
        if sym.unit is not None and sym.kind is not SymKind.MODULE_BLOCK:
            named = model.unit_named(sym.unit)
            if named is not None:
                return _class_of_unit(named)
    if model.in_runtime(ea) or model.in_runtime_tail(ea):
        return FuncClass.RUNTIME_C
    return FuncClass.LIBC_OTHER


# ---------------------------------------------------------------------------
# Table parsers
# ---------------------------------------------------------------------------


def parse_pointer_table(reader: MemoryReader, ea: int) -> list[int]:
    """Zero-terminated word table (caml_globals, caml_frametable)."""
    ws = reader.word_size
    out: list[int] = []
    while True:
        w = reader.word(ea + ws * len(out))
        if w == 0:
            return out
        out.append(w)
        if len(out) > _MAX_TABLE_ENTRIES:
            raise CamleonAnalysisError(ea, "pointer table is not terminated")


def parse_globals(reader: MemoryReader, ea: int) -> list[int]:
    """``caml_globals``: ``camlX.gc_roots`` addresses. Ref: cmm_helpers.ml global_table."""
    return parse_pointer_table(reader, ea)


def parse_segment_table(reader: MemoryReader, ea: int) -> list[Range]:
    """``caml_code_segments`` / ``caml_data_segments``: ``(begin, end)`` pairs, zero-terminated.

    Ref: cmm_helpers.ml segment_table; runtime/startup_nat.c (loop ``begin != 0``).
    """
    ws = reader.word_size
    out: list[Range] = []
    while True:
        base = ea + 2 * ws * len(out)
        begin = reader.word(base)
        if begin == 0:
            return out
        end = reader.word(base + ws)
        if end < begin:
            raise CamleonAnalysisError(base, f"segment end 0x{end:X} < begin 0x{begin:X}")
        out.append((begin, end))
        if len(out) > _MAX_TABLE_ENTRIES:
            raise CamleonAnalysisError(ea, "segment table is not terminated")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _unit_from_special(name: str, profile: Profile) -> str | None:
    """``camlFoo.code_begin`` / ``camlFoo__gc_roots`` ... -> ``Foo``."""
    sym = parse_symbol(name, prefer_sep=profile.symbol_sep)
    if sym.kind is SymKind.UNIT_SPECIAL:
        return sym.unit
    return None


def _unit_from_module_block(name: str, profile: Profile) -> str | None:
    """``camlFoo`` -> ``Foo``. flambda aliases (``camlFoo__Pccall_12``) are rejected."""
    sym = parse_symbol(name, prefer_sep=profile.symbol_sep)
    return sym.unit if sym.kind is SymKind.MODULE_BLOCK else None


def _guess_name(
    reader: MemoryReader, profile: Profile, block: int | None, addrs: Iterable[int | None]
) -> str | None:
    """Unit name from the unit-special symbols at the table addresses, else from the module
    block symbol. Specials come first: IDA keeps ONE name per address and, with flambda, the
    module block address often carries an alias (``camlStdlib__Pccall_1925``) instead."""
    for a in addrs:
        if a:
            n = _unit_from_special(reader.name(a), profile)
            if n:
                return n
    if block is not None:
        return _unit_from_module_block(reader.name(block), profile)
    return None


def _tail(seq: list, n: int) -> list:
    """Last ``n`` elements (``[]`` for n == 0)."""
    return seq[len(seq) - n :] if n else []


def _entry_symbol(symbols: Mapping[str, int], name: str) -> int | None:
    for sep in _UNIT_SEPS:
        ea = symbols.get(f"caml{name}{sep}entry")
        if ea is not None:
            return ea
    return None


def _runtime_ranges(symbols: Mapping[str, int]) -> tuple[Range, ...]:
    """Runtime asm code ``caml_system__code_begin .. caml_system__code_end`` (runtime/amd64.S).

    IDA keeps one name per address and, when the runtime's ``caml_hot`` section ends exactly
    where ``caml_system`` begins (seen with flambda builds), ``caml_system__code_begin`` is
    shadowed by ``caml_hot.code_end`` / ``caml_hot__code_end``: accept those as the begin.
    """
    end = symbols.get("caml_system__code_end")
    for name in ("caml_system__code_begin", "caml_hot.code_end", "caml_hot__code_end"):
        begin = symbols.get(name)
        if begin is not None and end is not None and begin < end:
            return ((begin, end),)
    return ()


def discover_units(
    reader: MemoryReader,
    symbols: Mapping[str, int],
    profile: Profile,
    entry_call_order: list[int] | None = None,
) -> ProgramModel:
    """Build the unit list from the link-time tables (works on stripped binaries).

    ``symbols`` maps names to addresses; only ``caml_{code,data}_segments`` (required),
    ``caml_globals``, ``caml_frametable``, ``caml_program``, ``caml_system__code_*`` and
    ``camlX.entry`` are looked up, so the global symbols that survive ``strip`` (ABI doc 11)
    are enough. Without the segment tables falls back to ``camlX.{code,data}_{begin,end}``
    names (unreliable: see docs/01 G5).

    ``entry_call_order``: direct call targets of ``caml_program`` in order (the IDA side
    extracts them). They give each unit's ``entry`` and its ``order``. Without them
    ``order`` is the table index, which equals the call order (asmlink.ml passes the same
    ``name_list`` to ``entry_point`` and the tables) and ``entry`` comes from ``camlX.entry``.
    """
    code_ea = symbols.get("caml_code_segments")
    data_ea = symbols.get("caml_data_segments")
    if code_ea is None or data_ea is None:
        return _discover_from_symbols(reader, symbols, profile)

    data = parse_segment_table(reader, data_ea)
    code = parse_segment_table(reader, code_ea)
    if not data:
        raise CamleonAnalysisError(data_ea, "empty caml_data_segments")
    n = len(data) - 1  # data table = [_startup, units...]
    glob_ea = symbols.get("caml_globals")
    globs = parse_globals(reader, glob_ea) if glob_ea is not None else []
    ft_ea = symbols.get("caml_frametable")
    fts = parse_pointer_table(reader, ft_ea) if ft_ea is not None else []

    unit_data = data[1:]
    unit_code: list[Range] = _tail(code, n) if len(code) >= n + 1 else [(0, 0)] * n
    startup_code: Range = code[len(code) - n - 1] if len(code) >= n + 1 else (0, 0)
    unit_ft: list[int | None] = list(_tail(fts, n)) if len(fts) >= n else [None] * n
    startup_ft = fts[0] if len(fts) == n + 2 else None  # [_startup, _system, units...]

    program_ea = symbols.get("caml_program") or (startup_code[0] or None)

    units: list[Unit] = []
    for i in range(n):
        d = unit_data[i]
        roots = next((g for g in globs if d[0] <= g < d[1]), None)
        # First word of gc_roots is the module block; it is 0 (empty list) under flambda.
        cand: int | None = None
        if roots is not None:
            w = reader.word(roots)
            cand = w if d[0] <= w < d[1] else None
        name = _guess_name(reader, profile, cand, (roots, unit_ft[i], d[0], unit_code[i][0]))
        name = name or f"unit_{i}"
        mblock = symbols.get(f"caml{name}", cand)
        units.append(
            Unit(
                name=name,
                code=unit_code[i],
                data=d,
                module_block=mblock,
                entry=_entry_symbol(symbols, name),
                frametable=unit_ft[i],
                gc_roots=roots,
                order=i,
            )
        )

    units = _apply_call_order(units, entry_call_order)
    startup = Unit(
        name=STARTUP_UNIT,
        code=startup_code,
        data=data[0],
        entry=program_ea,
        frametable=startup_ft,
        gc_roots=None,
        order=None,
    )
    return ProgramModel(profile.name, (startup, *units), _runtime_ranges(symbols))


def _apply_call_order(units: list[Unit], calls: list[int] | None) -> list[Unit]:
    """Set ``entry``/``order`` from caml_program's call targets (those inside a unit's code)."""
    if not calls:
        return units
    rank: dict[int, tuple[int, int]] = {}  # unit index -> (rank, entry)
    for target in calls:
        for i, u in enumerate(units):
            if u.contains_code(target):
                rank.setdefault(i, (len(rank), target))
                break
    if not rank:
        return units
    out: list[Unit] = []
    for i, u in enumerate(units):
        r = rank.get(i)
        out.append(
            Unit(
                u.name, u.code, u.data, u.module_block,
                r[1] if r else u.entry, u.frametable, u.gc_roots, r[0] if r else None,
            )
        )  # fmt: skip
    return out


def _discover_from_symbols(
    reader: MemoryReader, symbols: Mapping[str, int], profile: Profile
) -> ProgramModel:
    """Fallback without segment tables: ``camlX.{code,data}_{begin,end}`` names."""
    found: dict[str, dict[str, int]] = {}
    for name, ea in symbols.items():
        unit = _unit_from_special(name, profile)
        if unit is None:
            continue
        sym = parse_symbol(name, prefer_sep=profile.symbol_sep)
        found.setdefault(unit, {})[sym.name or ""] = ea
    units: list[Unit] = []
    for name, f in sorted(found.items(), key=lambda kv: kv[1].get("code_begin", 0)):
        if not all(k in f for k in ("code_begin", "code_end", "data_begin", "data_end")):
            continue
        mblock = symbols.get(f"caml{name}")
        units.append(
            Unit(
                name=name,
                code=(f["code_begin"], f["code_end"]),
                data=(f["data_begin"], f["data_end"]),
                module_block=mblock,
                entry=f.get("entry"),
                frametable=f.get("frametable"),
                gc_roots=f.get("gc_roots"),
            )
        )
    return ProgramModel(profile.name, tuple(units), _runtime_ranges(symbols))
