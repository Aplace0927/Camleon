"""Pure presentation helpers for the program model (WP3.4): folder layout, unit chooser rows.

No ``ida_*`` here so the logic is unit-testable; ``src/modules/program_ui.py`` applies it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from src.core.program import FuncClass, ProgramModel, Unit

# Function-window folder per class. The user/stdlib ones get one subfolder per unit.
FOLDER_ROOTS: dict[FuncClass, str] = {
    FuncClass.OCAML_USER: "OCaml",
    FuncClass.OCAML_STDLIB: "OCaml stdlib",
    FuncClass.GENERATED_HELPER: "Helpers",
    FuncClass.RUNTIME_C: "Runtime",
    FuncClass.LIBC_OTHER: "Other",
}
_PER_UNIT = (FuncClass.OCAML_USER, FuncClass.OCAML_STDLIB)

# Function background colours (IDA BGR 0xBBGGRR): light tints, readable on both themes.
CLASS_COLORS: dict[FuncClass, int] = {
    FuncClass.OCAML_USER: 0xC8F0C8,  # green
    FuncClass.OCAML_STDLIB: 0xF0E0C8,  # blue-grey
    FuncClass.GENERATED_HELPER: 0xC8E8F8,  # sand
    FuncClass.RUNTIME_C: 0xD8D8F8,  # rose
    FuncClass.LIBC_OTHER: 0xE0E0E0,  # grey
}


def _clean(name: str) -> str:
    return name.replace("/", "_") or "_"


def folder_for(cls: FuncClass, unit: Unit | None) -> str:
    """Folder path (no leading slash) for a function of class ``cls`` in ``unit``."""
    root = FOLDER_ROOTS[cls]
    if cls in _PER_UNIT and unit is not None:
        return f"{root}/{_clean(unit.name)}"
    return root


def managed_folders(model: ProgramModel) -> frozenset[str]:
    """Every folder path :func:`folder_for` can produce for this model (what we own)."""
    out = {FOLDER_ROOTS[c] for c in FuncClass}
    for u in model.units:
        if not u.is_startup:
            for cls in _PER_UNIT:
                out.add(folder_for(cls, u))
    return frozenset(out)


def unit_kind(u: Unit) -> str:
    return "startup" if u.is_startup else "stdlib" if u.is_stdlib else "user"


@dataclass(slots=True, frozen=True)
class UnitRow:
    unit: Unit
    kind: str
    code_size: int
    data_size: int
    nfuncs: int


COLUMNS = ("#", "Unit", "Kind", "Code size", "Data size", "Functions")


def unit_rows(
    model: ProgramModel, counts: Mapping[str, int] | None = None, user_only: bool = False
) -> list[UnitRow]:
    """Unit chooser rows in link order (startup first); ``counts`` maps unit name -> #functions."""
    counts = counts or {}
    units = sorted(model.units, key=lambda u: (u.order is not None, u.order or 0, u.code[0]))
    return [
        UnitRow(
            u, unit_kind(u), max(0, u.code[1] - u.code[0]), max(0, u.data[1] - u.data[0]),
            counts.get(u.name, 0),
        )  # fmt: skip
        for u in units
        if not user_only or unit_kind(u) == "user"
    ]


def row_cells(row: UnitRow) -> list[str]:
    u = row.unit
    order = f"{u.order}" if u.order is not None else "-"
    return [order, u.name, row.kind, f"0x{row.code_size:X}", f"0x{row.data_size:X}", str(row.nfuncs)]


JUMP_TARGETS = ("entry", "module", "code", "data")


def jump_target(u: Unit, what: str = "entry") -> int | None:
    """Address to jump to for a unit: ``entry`` (falls back to code begin), ``module`` block,
    ``code`` begin, ``data`` begin. ``None`` if the unit has no such address."""
    if what == "entry":
        ea = u.entry or (u.code[0] if u.code[0] < u.code[1] else None)
    elif what == "module":
        ea = u.module_block
    elif what == "code":
        ea = u.code[0] if u.code[0] < u.code[1] else None
    elif what == "data":
        ea = u.data[0] if u.data[0] < u.data[1] else None
    else:
        raise ValueError(f"unknown jump target {what!r}")
    return ea or None


def count_by_unit(model: ProgramModel, funcs: Iterable[tuple[int, str]]) -> dict[str, int]:
    """Number of functions whose code lies in each unit."""
    out: dict[str, int] = {}
    for ea, _name in funcs:
        u = model.code_unit_of(ea)
        if u is not None:
            out[u.name] = out.get(u.name, 0) + 1
    return out


def count_by_class(model: ProgramModel, funcs: Iterable[tuple[int, str]]) -> dict[FuncClass, int]:
    out = dict.fromkeys(FuncClass, 0)
    for ea, name in funcs:
        out[model.class_of(ea, name)] += 1
    return out
