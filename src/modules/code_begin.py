"""Name the function hidden behind ``camlX.code_begin`` on stripped binaries (Phase 2 / N5).

The first function of a unit (and of the startup unit: ``caml_program``) sits at the address of
``camlX.code_begin`` / the previous unit's ``code_end``. IDA keeps one name per address, so the
function is called ``camlX.code_begin``, its module field stays ``field_<i>`` and callers show
``camlX_code_begin(...)``. The ELF ``.dynsym`` (kept by ``strip``) still has the real symbol
(``src.core.elfsyms``); without it (not an ELF, no dynsym) the frametable ``defname`` of the
function's call sites gives the binding name (``src.core.codebegin``, no stamp).

Analysis: ``find_hidden`` (no IDB mutation). Apply: ``apply_hidden`` renames the function and
leaves a comment with the boundary symbol it replaces. Only a function whose *current* name is
a boundary symbol is touched, so a human rename is never overwritten and a rerun finds nothing
to do (idempotent). Runs first in Identify All, so module fields and callers see the real name.
"""

from __future__ import annotations

from dataclasses import dataclass

import ida_bytes
import ida_funcs
import ida_kernwin
import ida_nalt
import ida_segment
import idautils

from src.core import codebegin, elfsyms
from src.core.abi import Profile
from src.core.codebegin import is_boundary_name
from src.core.program import ProgramModel
from src.core.report import ApplyReport
from src.ida import log, naming
from src.ida.reader import IdaReader
from src.modules.symbol import detect_idb_profile

COMMENT_PREFIX = "[Camleon] same address as "


@dataclass(frozen=True, slots=True)
class Hidden:
    """A function whose own symbol is shadowed by a unit-boundary symbol."""

    ea: int
    current: str  # the boundary name IDA shows (``camlX.code_begin``)
    new_name: str | None  # recovered name, ``None`` if no source knows it
    source: str  # ``"dynsym"`` | ``"defname"`` | ``""``


# --------------------------------------------------------------------------- analysis


def _image_bases() -> list[int]:
    bases = [ida_nalt.get_imagebase()]
    first = ida_segment.get_first_seg()
    if first is not None:
        bases.append(first.start_ea)
    return list(dict.fromkeys(bases))


def dynsym_aliases(reader: IdaReader | None = None) -> dict[int, list[str]]:
    """``address -> [names]`` of every address with several ``.dynsym`` names ({} if none/no ELF)."""
    reader = reader or IdaReader()
    for base in _image_bases():
        syms = elfsyms.read_dynsym(reader, base)
        if syms:
            return elfsyms.names_by_address(syms)
    return {}


def hidden_candidates() -> list[tuple[int, str]]:
    """``(function start, boundary name)`` of every function currently named like a unit boundary."""
    out: list[tuple[int, str]] = []
    for ea, name in idautils.Names():
        if not is_boundary_name(name):
            continue
        f = ida_funcs.get_func(ea)
        if f is not None and f.start_ea == ea:
            out.append((ea, name))
    return out


def _defname_names(
    cands: list[tuple[int, str]], model: ProgramModel, profile: Profile
) -> dict[int, str]:
    """Binding names from the frametable debuginfo of the call sites of each candidate function."""
    from src.modules import frametable  # local: only the fallback needs the frametable parser

    index = frametable.parse_units(model, include_stdlib=True, profile=profile).index()
    out: dict[int, str] = {}
    for ea, _name in cands:
        unit = model.code_unit_of(ea)
        f = ida_funcs.get_func(ea)
        if unit is None or f is None or unit.is_startup:
            continue
        defnames = [
            d.debuginfo[-1].defname  # outermost entry of the inlining chain = the function itself
            for d in index.in_range(f.start_ea, f.end_ea)
            if d.debuginfo
        ]
        name = codebegin.name_from_defnames(unit.name, defnames, profile)
        if name:
            out[ea] = name
    return out


def find_hidden(
    model: ProgramModel | None = None,
    profile: Profile | None = None,
    *,
    use_dynsym: bool = True,
    use_defname: bool = True,
) -> list[Hidden]:
    """Functions named like a unit boundary, with the real name when a source knows it.

    ``use_defname`` needs ``model`` (the frametable of each unit is found through it).
    """
    profile = profile or detect_idb_profile()
    cands = hidden_candidates()
    if not cands:
        return []
    aliases = dynsym_aliases() if use_dynsym else {}
    found: dict[int, tuple[str, str]] = {}
    for ea, cur in cands:
        real = codebegin.resolve_alias(cur, aliases.get(ea, []), profile)
        if real:
            found[ea] = (real, "dynsym")
    rest = [(ea, cur) for ea, cur in cands if ea not in found]
    if rest and use_defname and model is not None:
        try:
            for ea, real in _defname_names(rest, model, profile).items():
                found[ea] = (real, "defname")
        except Exception as exc:  # noqa: BLE001 - a fallback must never break the run
            log.debug(f"code_begin: defname fallback failed: {exc}")
    return [Hidden(ea, cur, *found.get(ea, (None, ""))) for ea, cur in cands]


# --------------------------------------------------------------------------- apply


def apply_hidden(hidden: list[Hidden]) -> ApplyReport:
    """Rename each recovered function, keep the boundary symbol in a comment. Idempotent."""
    report = ApplyReport()
    for h in hidden:
        if h.new_name is None:
            report.add_skip("no source for the real name")
            continue
        if not is_boundary_name(naming.current_name(h.ea)):
            report.add_skip("already renamed")  # re-checked: names may have changed since analysis
            continue
        if not naming.safe_set_name(h.ea, h.new_name, force=True):
            report.add_failure(h.ea, f"cannot rename {h.current} to {h.new_name}")
            continue
        note = f"{COMMENT_PREFIX}{h.current}"
        if not ida_bytes.get_cmt(h.ea, True):  # never replace a human's repeatable comment
            ida_bytes.set_cmt(h.ea, note, True)
        report.add_ok()
    return report


def recover_hidden_names(
    model: ProgramModel | None = None,
    profile: Profile | None = None,
    *,
    use_dynsym: bool = True,
    use_defname: bool = True,
) -> ApplyReport:
    """Find and rename every function hidden behind a boundary symbol; logs one summary line."""
    try:
        hidden = find_hidden(model, profile, use_dynsym=use_dynsym, use_defname=use_defname)
        report = apply_hidden(hidden)
    except Exception as exc:  # noqa: BLE001 - Identify All must go on without this step (C8)
        report = ApplyReport()
        report.add_failure(None, f"{type(exc).__name__}: {exc}")
        log.warn(f"code_begin aliases: {type(exc).__name__}: {exc}")
        return report
    if hidden:
        log.info(f"code_begin aliases: {len(hidden)} found, {report.summary()}")
    return report


# --------------------------------------------------------------------------- action


def recover_hidden_names_action() -> None:
    """Action: give the function behind ``camlX.code_begin`` its real name (stripped binaries)."""
    from src.modules import program

    try:
        model = program.get_program_model()
    except Exception as exc:  # noqa: BLE001 - C4: never raise into IDA
        log.warn(f"code_begin: no program model ({exc}); using the dynamic symbol table only")
        model = None
    ida_kernwin.show_wait_box("Camleon: recovering function names behind code_begin...")
    try:
        report = recover_hidden_names(model)
    except Exception as exc:  # noqa: BLE001
        log.error(f"code_begin: {type(exc).__name__}: {exc}")
        return
    finally:
        ida_kernwin.hide_wait_box()
    if report.ok == 0 and report.failed == 0:
        log.info("code_begin: nothing to rename")
