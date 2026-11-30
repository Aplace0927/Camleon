"""Naming helpers (contract C6): sanitising, idempotent prefixes, safe renames."""
from __future__ import annotations

import re

import ida_bytes
import ida_name

from src.ida import log

_INVALID = re.compile(r"[^A-Za-z0-9_.$@?]")


def sanitize(name: str) -> str:
    """Return a valid, non-empty IDA identifier derived from ``name``."""
    out = _INVALID.sub("_", name or "")
    if not out:
        out = "_"
    if out[0].isdigit():
        out = "_" + out
    if not ida_name.is_ident(out):
        out = re.sub(r"[.$@?]", "_", out)
        if not ida_name.is_ident(out):
            out = "_" + re.sub(r"[^A-Za-z0-9_]", "_", out)
    return out


def add_prefix(prefix: str, name: str) -> str:
    """Prepend ``prefix`` unless ``name`` already starts with it."""
    return name if name.startswith(prefix) else prefix + name


def has_user_name(ea: int) -> bool:
    """True for names given by the human *or* imported from the symbol table."""
    return bool(ida_bytes.has_user_name(ida_bytes.get_flags(ea)))


def is_dummy_name(ea: int) -> bool:
    """True if ``ea`` carries only IDA's auto-generated name (``unk_..``, ``loc_..``, ``byte_..``).

    False for unnamed addresses and for any real (user, imported or Camleon) name.
    """
    return bool(ida_bytes.has_dummy_name(ida_bytes.get_flags(ea)))


def current_name(ea: int) -> str:
    """Real name at ``ea``; ``""`` if unnamed or only IDA's dummy name."""
    if is_dummy_name(ea):
        return ""
    return ida_name.get_name(ea) or ""


def is_camleon_name(ea: int) -> bool:
    """True if ``ea`` carries a non-user, non-dummy name (what safe_set_name writes).

    Camleon names are set with SN_AUTO, so IDA does not flag them as user names.
    """
    flags = ida_bytes.get_flags(ea)
    return (
        ida_bytes.has_any_name(flags)
        and not ida_bytes.has_user_name(flags)
        and not ida_bytes.has_dummy_name(flags)
    )


def safe_set_name(ea: int, name: str, *, force: bool = False) -> bool:
    """Set a name without clobbering human names. Never raises.

    Names are written with SN_AUTO so they stay "non-user": Camleon can re-label
    its own output on every run. Names given by the human are protected, and so
    are names imported from the binary's symbol table (e.g. ``camlFoo.bar_12``,
    ``camlFoo.29``): IDA flags those as user names, so this returns False for
    them unless ``force=True``.
    """
    try:
        if not force and has_user_name(ea):
            log.debug(f"keep user name at {log.fmt_ea(ea)}: {ida_name.get_name(ea)}")
            return False
        clean = sanitize(name)
        if ida_name.get_name(ea) == clean:
            return True
        ok = ida_name.set_name(
            ea, clean, ida_name.SN_AUTO | ida_name.SN_NOWARN | ida_name.SN_FORCE
        )
        if not ok:
            log.debug(f"set_name failed at {log.fmt_ea(ea)}: {clean}")
        return bool(ok)
    except Exception as exc:  # noqa: BLE001 - must never raise into IDA
        log.debug(f"safe_set_name error at {log.fmt_ea(ea)}: {exc}")
        return False


def set_header_name(obj_ea: int, obj_name: str, word_size: int = 8) -> bool:
    return safe_set_name(obj_ea - word_size, add_prefix("HDR__", obj_name))
