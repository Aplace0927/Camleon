"""OCaml symbol parsing/formatting. Ref: ABI doc sections 5, 6, 12; middle_end/compilenv.ml,
asmcomp/emitaux.ml (emit_symbol escaping), cmm_helpers.ml (generated helpers)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from src.core.abi import Profile


class SymKind(Enum):
    FUNCTION = "function"
    MODULE_BLOCK = "module_block"
    UNIT_SPECIAL = "unit_special"
    STATIC_DATA = "static_data"
    FLAMBDA_CLOSURE = "flambda_closure"
    FLAMBDA_SET_OF_CLOSURES = "flambda_set_of_closures"
    FLAMBDA_CONST = "flambda_const"
    GENERATED_HELPER = "generated_helper"
    RUNTIME = "runtime"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class Sym:
    raw: str
    kind: SymKind
    unit: str | None = None
    name: str | None = None  # unescaped, without stamp
    stamp: int | None = None
    sep: str | None = None


# ABI doc section 6: per-unit symbols
_UNIT_SPECIALS = frozenset(
    {"entry", "gc_roots", "code_begin", "code_end", "data_begin", "data_end", "frametable"}
)
# cmm_helpers.ml: caml_curryN, caml_curryN_K, caml_curryN_K_app, caml_tuplifyN, caml_applyN, caml_sendN
_HELPER_RE = re.compile(
    r"^caml_(curry\d+(_\d+(_app)?)?|tuplify\d+|apply\d+|send\d+|sendself\d+|sendcache\d+)$"
)
_ESC_RE = re.compile(r"\$([0-9a-fA-F]{2})")
_STAMP_RE = re.compile(r"^(.*)_(\d+)$", re.DOTALL)
_CONST_RE = re.compile(r"^(const_block|apply_arg)_\d+$")
_SET_RE = re.compile(r"^set_of_closures_\d+$")
_PLAIN = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")


def unescape(s: str) -> str:
    """Undo ``$xx`` hex escapes (emitaux.ml emit_symbol, Linux escape prefix ``$``)."""
    return _ESC_RE.sub(lambda m: chr(int(m.group(1), 16)), s)


def escape(s: str, keep: str = "") -> str:
    """Inverse of :func:`unescape`; ``keep`` chars (the separator) pass through."""
    return "".join(c if c in _PLAIN or c in keep else f"${ord(c):02x}" for c in s)


def _classify_tail(unit: str, tail: str, sep: str, raw: str) -> Sym:
    """Classify the part after ``caml<Unit><sep>``."""
    if tail in _UNIT_SPECIALS:
        return Sym(raw, SymKind.UNIT_SPECIAL, unit, tail, None, sep)
    if tail.isdigit():
        return Sym(raw, SymKind.STATIC_DATA, unit, None, int(tail), sep)
    if _SET_RE.match(tail):
        m = _STAMP_RE.match(tail)
        assert m
        return Sym(raw, SymKind.FLAMBDA_SET_OF_CLOSURES, unit, m.group(1), int(m.group(2)), sep)
    if _CONST_RE.match(tail):
        m = _STAMP_RE.match(tail)
        assert m
        return Sym(raw, SymKind.FLAMBDA_CONST, unit, m.group(1), int(m.group(2)), sep)
    is_closure = False
    body = tail
    if tail.endswith("_closure") and _STAMP_RE.match(tail[: -len("_closure")]):
        is_closure = True
        body = tail[: -len("_closure")]
    m = _STAMP_RE.match(body)
    if m:
        kind = SymKind.FLAMBDA_CLOSURE if is_closure else SymKind.FUNCTION
        return Sym(raw, kind, unit, unescape(m.group(1)), int(m.group(2)), sep)
    return Sym(raw, SymKind.OTHER, unit, unescape(tail), None, sep)


def parse_symbol(raw: str, prefer_sep: str | None = None) -> Sym:
    """Classify a symbol and split it into unit / name / stamp.

    Splitting rules:
      * ``.`` separator (5.1+ Linux): split at the FIRST ``.`` (unit names never contain
        one; escaped names keep their literal dots, e.g. ``anon_fn$5bx.ml$3a5...``).
        ``Stdlib__List`` is therefore a unit name: ``camlStdlib__List.map_123``.
      * ``__`` separator (5.0, and flambda aliases ``camlX__name_N`` in any version): no
        dot, so split at the LAST ``__``. ``camlStdlib__List__map_123`` => unit
        ``Stdlib__List``, name ``map``. Limits: a user function whose own name contains
        ``__`` is split wrongly; ``camlStdlib__List`` (no digit/special tail after the last
        ``__``) is treated as a module block, never as unit ``Stdlib`` + name ``List``.
      * Without ``prefer_sep`` a ``camlX__foo_12`` is reported as FUNCTION; pass
        ``prefer_sep="."`` (a 5.1+ profile) to read it as a flambda alias (FLAMBDA_CONST).
    """
    if not raw.startswith("caml"):
        return Sym(raw, SymKind.OTHER)
    rest = raw[4:]
    if rest.startswith("_"):
        if _HELPER_RE.match(raw):
            return Sym(raw, SymKind.GENERATED_HELPER, None, rest[1:])
        return Sym(raw, SymKind.RUNTIME, None, rest[1:])
    if not rest or not rest[0].isupper():
        return Sym(raw, SymKind.OTHER)

    if "." in rest:
        unit, tail = rest.split(".", 1)
        if not tail:
            return Sym(raw, SymKind.OTHER, unit)
        return _classify_tail(unit, tail, ".", raw)

    idx = rest.rfind("__")
    if idx > 0 and idx + 2 < len(rest):
        unit, tail = rest[:idx], rest[idx + 2 :]
        sym = _classify_tail(unit, tail, "__", raw)
        if sym.kind not in (SymKind.OTHER,):
            if sym.kind is SymKind.FUNCTION and prefer_sep == ".":
                return Sym(raw, SymKind.FLAMBDA_CONST, unit, sym.name, sym.stamp, "__")
            return sym
    return Sym(raw, SymKind.MODULE_BLOCK, rest, None, None, None)


def format_symbol(unit: str, name: str, stamp: int | None, profile: Profile) -> str:
    """Build ``caml<Unit><sep><name>_<stamp>`` using the profile's separator."""
    sep = profile.symbol_sep
    keep = sep if len(sep) == 1 else ""  # emitaux.ml: only a 1-char separator passes unescaped
    out = f"caml{unit}{sep}{escape(name, keep)}"
    if stamp is not None:
        out += f"_{stamp}"
    return out
