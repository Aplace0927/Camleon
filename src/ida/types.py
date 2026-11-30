"""IDA local-type helpers (contract C5). Every call reports failure."""
from __future__ import annotations

from uuid import uuid4

import ida_funcs
import ida_nalt
import ida_typeinf

from src.core import abi
from src.ida import log

_PT = ida_typeinf.PT_SIL


def til() -> ida_typeinf.til_t:
    return ida_typeinf.get_idati()


def declare(decl: str) -> bool:
    """Parse declarations into the IDB til (replacing existing definitions)."""
    errors = ida_typeinf.parse_decls(til(), decl, None, _PT | ida_typeinf.PT_REPLACE)
    if errors != 0:
        log.error(f"declare failed ({errors} errors): {decl}")
        return False
    return True


def get_named_tinfo(name: str) -> ida_typeinf.tinfo_t | None:
    tif = ida_typeinf.tinfo_t()
    if tif.get_named_type(til(), name):
        return tif
    return None


def type_exists(name: str) -> bool:
    return get_named_tinfo(name) is not None


def _layout(tif: ida_typeinf.tinfo_t) -> list[tuple[int, str, str]] | None:
    udt = ida_typeinf.udt_type_data_t()
    if not tif.get_udt_details(udt):
        return None
    return [(m.offset, m.name, str(m.type)) for m in udt]


def struct_has_fields(name: str, fields: list[tuple[str, int, int]]) -> bool:
    """Whether named members have usable word types at the required byte offsets."""
    def word_value(tif: ida_typeinf.tinfo_t) -> bool:
        return tif.get_size() == abi.WORD_SIZE and (
            tif.is_integral() or tif.is_ptr() or tif.is_enum()
        )

    tif = get_named_tinfo(name)
    udt = ida_typeinf.udt_type_data_t()
    if tif is None or not tif.get_udt_details(udt):
        return False
    actual = {m.name: m for m in udt}
    for member, offset, size in fields:
        m = actual.get(member)
        if m is None or m.offset != offset * 8:
            return False
        if member == "extra_params":
            arr = ida_typeinf.array_type_data_t()
            if (
                not m.type.is_array() or not m.type.get_array_details(arr)
                or arr.nelems < size // abi.WORD_SIZE
                or not word_value(arr.elem_type)
            ):
                return False
        elif m.size != size * 8 or not word_value(m.type):
            return False
    return True


def struct_member_names(name: str) -> set[str]:
    """Names of the members of local UDT ``name`` (empty when it is not a struct)."""
    tif = get_named_tinfo(name)
    udt = ida_typeinf.udt_type_data_t()
    if tif is None or not tif.get_udt_details(udt):
        return set()
    return {m.name for m in udt}


def struct_has_member_comments(name: str) -> bool:
    """Whether a local UDT carries user annotations that replacement would erase."""
    tif = get_named_tinfo(name)
    udt = ida_typeinf.udt_type_data_t()
    if tif is None or not tif.get_udt_details(udt):
        return False
    return any(getattr(m, "cmt", "") or getattr(m, "rptcmt", "") for m in udt)


def get_type_cmt(name: str) -> str:
    tif = get_named_tinfo(name)
    return (tif.get_type_cmt() or "") if tif is not None else ""


def mark_struct(name: str, text: str) -> bool:
    """Persist a type comment identifying a Camleon declaration."""
    tif = get_named_tinfo(name)
    if tif is None:
        return False
    if get_type_cmt(name) == text:
        return True
    try:
        tif.set_type_cmt(text)
        if get_type_cmt(name) == text:
            return True
        code = tif.set_named_type(til(), name, ida_typeinf.NTF_REPLACE)
        if code != ida_typeinf.TERR_OK or get_type_cmt(name) != text:
            log.warn(f"cannot persist type comment on {name}")
            return False
    except Exception as exc:  # noqa: BLE001
        log.debug(f"cannot set type comment on {name}: {exc}")
        return False
    return True


def layout_matches(name: str, fields: list[str]) -> bool:
    """True if the existing ``struct name`` has exactly the layout ``fields`` would declare."""
    existing = get_named_tinfo(name)
    if existing is None:
        return False
    # A fixed probe name can belong to an imported/user type. Never parse with PT_REPLACE here.
    tmp = f"{name}__camleon_probe_{uuid4().hex}"
    while type_exists(tmp):
        tmp = f"{name}__camleon_probe_{uuid4().hex}"
    decl = f"struct {tmp} {{ {' '.join(f + ';' for f in fields)} }};"
    if ida_typeinf.parse_decls(til(), decl, None, _PT) != 0:
        log.error(f"cannot probe layout of {name}")
        return False
    try:
        probe = get_named_tinfo(tmp)
        return (
            probe is not None
            and probe.get_size() == existing.get_size()
            and _layout(probe) == _layout(existing)
        )
    finally:
        ida_typeinf.del_named_type(til(), tmp, ida_typeinf.NTF_TYPE)


def ensure_struct(
    name: str,
    fields: list[str],
    *,
    expected_from: list[list[str]] | None = None,
    marker: str | None = None,
) -> bool:
    """Declare ``struct name`` if missing; replace it if its layout differs.

    ``expected_from``: other field lists the existing struct is *expected* to have (e.g. the
    domain state of the default profile when the binary turns out to be another version); a
    replacement of such a layout is logged at INFO instead of WARN (a user-edited struct, which
    matches none of them, still warns). With ``marker``, an existing struct whose type comment
    does not start with it was not declared by Camleon (imported from DWARF/PDB, see
    :func:`mark_struct`): replacing it is expected too.
    """
    decl = f"struct {name} {{ {' '.join(f + ';' for f in fields)} }};"
    if get_named_tinfo(name) is None:
        return declare(decl)
    if layout_matches(name, fields):
        return True
    expected = (marker is not None and not (get_type_cmt(name) or "").startswith(marker)) or any(
        layout_matches(name, other) for other in expected_from or ()
    )
    (log.info if expected else log.warn)(f"struct {name} layout differs, replacing")
    return declare(decl)


def _parse(decl: str) -> ida_typeinf.tinfo_t | None:
    tif = ida_typeinf.tinfo_t()
    text = decl if decl.rstrip().endswith(";") else decl + ";"
    if ida_typeinf.parse_decl(tif, til(), text, _PT) is None:
        log.error(f"cannot parse declaration: {decl}")
        return None
    return tif


def _apply(ea: int, tif: ida_typeinf.tinfo_t, what: str) -> bool:
    if not ida_typeinf.apply_tinfo(ea, tif, ida_typeinf.TINFO_DEFINITE):
        log.error(f"apply_tinfo failed at {log.fmt_ea(ea)}: {what}")
        return False
    return True


def apply_named_type(ea: int, name: str) -> bool:
    tif = get_named_tinfo(name)
    if tif is None:
        log.error(f"unknown type {name} (apply at {log.fmt_ea(ea)})")
        return False
    return _apply(ea, tif, name)


def apply_decl(ea: int, decl: str) -> bool:
    tif = _parse(decl)
    return tif is not None and _apply(ea, tif, decl)


def set_func_prototype(func_ea: int, decl: str) -> bool:
    """``decl`` is a full C prototype (``__usercall``, ``@<reg>`` allowed)."""
    return apply_decl(func_ea, decl)


def set_func_cmt(func_ea: int, text: str, repeatable: bool = True) -> bool:
    """Set the comment of the function containing ``func_ea``. Returns success."""
    func = ida_funcs.get_func(func_ea)
    if func is None:
        log.warn(f"no function at {log.fmt_ea(func_ea)} for comment")
        return False
    return bool(ida_funcs.set_func_cmt(func, text, repeatable))


def ensure_value_typedef() -> bool:
    if type_exists("value"):
        return True
    return declare("typedef long long value;")


# --- Phase 2 / S8: enums -----------------------------------------------------------------------


def enum_members(name: str) -> list[tuple[str, int]] | None:
    """``(member, value)`` of the local enum ``name`` in declaration order (None: no such enum)."""
    tif = get_named_tinfo(name)
    if tif is None or not tif.is_enum():
        return None
    etd = ida_typeinf.enum_type_data_t()
    if not tif.get_enum_details(etd):
        return None
    return [(etd[i].name, etd[i].value) for i in range(etd.size())]


def ensure_enum(name: str, members: tuple[tuple[str, int], ...], nbytes: int = 8) -> bool:
    """Create the enum ``name`` (decimal, ``nbytes`` wide) or replace it when its members differ.

    Members with the same value are allowed (they are told apart by the number-format *serial*,
    in declaration order). Idempotent.
    """
    if enum_members(name) == list(members):
        return True
    etd = ida_typeinf.enum_type_data_t()
    etd.set_nbytes(nbytes)
    etd.set_enum_radix(10, False)
    for mname, value in members:
        edm = ida_typeinf.edm_t()
        edm.name = mname
        edm.value = value
        etd.push_back(edm)
    tif = ida_typeinf.tinfo_t()
    if not tif.create_enum(etd):
        log.error(f"cannot create enum {name}")
        return False
    code = tif.set_named_type(til(), name, ida_typeinf.NTF_REPLACE)
    if code != ida_typeinf.TERR_OK:
        log.error(f"cannot save enum {name} ({ida_typeinf.tinfo_errstr(code)})")
        return False
    return True


# --- Part 2 / WP2.1: reading the current function type (never mutates) ----------------------


def func_tinfo(ea: int) -> ida_typeinf.tinfo_t | None:
    """The type currently attached to ``ea`` (user-set, DWARF, guessed), or ``None``."""
    tif = ida_typeinf.tinfo_t()
    return tif if ida_nalt.get_tinfo(tif, ea) else None


def type_text(ea: int) -> str:
    """Printed form of the type at ``ea`` (``""`` if none). Comparable with :func:`decl_text`."""
    tif = func_tinfo(ea)
    return str(tif) if tif is not None else ""


def decl_text(decl: str) -> str | None:
    """Printed form of the type ``decl`` declares (``None`` if it does not parse)."""
    tif = _parse(decl)
    return str(tif) if tif is not None else None


def is_user_type(ea: int) -> bool:
    """IDA's "type was set by the user (or imported from debug info), not guessed" flag."""
    return bool(ida_nalt.is_userti(ea))


def is_trivial_func_type(tif: ida_typeinf.tinfo_t) -> bool:
    """A function type that says nothing: no parameters and not a ``__usercall``.

    This is what DWARF import leaves on every OCaml function (``void __cdecl()``, flagged as
    user type) and what Hex-Rays guesses (``__int64 __fastcall f()``).
    """
    if not tif.is_func():
        return False
    ftd = ida_typeinf.func_type_data_t()
    if not tif.get_func_details(ftd):
        return False
    return ftd.size() == 0 and not ida_typeinf.is_user_cc(ftd.cc)
