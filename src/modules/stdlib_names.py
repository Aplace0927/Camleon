"""The Stdlib knowledge base applied to the IDB: argument names, function comments, bool / unit results (S1).

``src.core.stdlib_kb`` knows the Stdlib by name. This module is the IDA side of the three places that use it:

* :func:`arg_names` - the parameter names of a Stdlib function's prototype (``closure.apply_prototype``);
* :func:`annotate` - a repeatable function comment ``Camleon: List.map : ('a -> 'b) -> 'a list -> 'b list`` that
  shows at every call in the listing (never over a comment of the user);
* :func:`result_kind` - the bool / unit result of a Stdlib function, for S9's ``Val_false`` / ``Val_unit`` names
  (:mod:`src.modules.hexrays_values`).

Nothing here renames anything: ``camlStdlib.$5e_139`` stays what it is (other modules parse OCaml symbol
names); the readable name is a comment. A name is trusted only when the arity of the table equals the arity
of the function (a local helper that happens to be called ``map`` is not ``List.map``).
"""

from __future__ import annotations

import ida_funcs
import ida_loader
import ida_name
import ida_nalt
import ida_typeinf

from src.core import stdlib_kb
from src.core.abi import DEFAULT_PROFILE, Profile
from src.core.values import Kind
from src.ida import log, types

_PREFIX = "Camleon: "  # same marker as the "args 11+" note of closure.apply_prototype
enabled = True  # False: the table is ignored (tests compare against the plain behaviour)
_MAX_TYPE = 100  # characters of the printed type kept in a comment
_profile: list[tuple[tuple[str, str], Profile]] = []  # the OCaml profile of the open database


def current_profile() -> Profile:
    """The OCaml profile of this IDB (detected once per database: it scans the names)."""
    key = (ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "", ida_nalt.retrieve_input_file_md5().hex())
    if not _profile or _profile[0][0] != key:
        from src.modules import symbol  # local: keeps the module importable without symbol

        _profile[:] = [(key, symbol.detect_idb_profile())]
    return _profile[0][1]


def entry_of(ea: int, profile: Profile = DEFAULT_PROFILE, raw: str | None = None) -> stdlib_kb.Entry | None:
    """The knowledge-base entry of the function at ``ea`` (None: not a Stdlib function the table knows)."""
    name = raw if raw is not None else (ida_name.get_name(ea) or "")
    if not enabled or not name.startswith("caml"):
        return None
    try:
        return stdlib_kb.symbol_entry(name, profile.version, profile.symbol_sep)
    except Exception as exc:  # noqa: BLE001 - a table problem never stops an analysis
        log.debug(f"stdlib kb: {name}: {type(exc).__name__}: {exc}")
        return None


def arg_names(ea: int, name: str, arity: int, profile: Profile = DEFAULT_PROFILE) -> list[str] | None:
    """Parameter names for the prototype of ``name`` at ``ea`` taking ``arity`` arguments (None: keep ``a<i>``)."""
    if arity <= 0:
        return None  # a tupled function (negative arity) takes one tuple: the type does not say which
    e = entry_of(ea, profile, name)
    if e is None or e.arity != arity or len(e.args) != arity:
        return None
    return list(e.args)


def comment_text(e: stdlib_kb.Entry, variant_note: bool = True) -> str:
    """``List.nth : 'a list -> int -> 'a  (raises Failure, Invalid_argument)``."""
    shown = e.type_text if len(e.type_text) <= _MAX_TYPE else e.type_text[: _MAX_TYPE - 3] + "..."
    text = f"{e.display} : {shown}" if shown else e.display
    if e.variant and variant_note:
        text += "  [tail-modulo-cons variant: dst, offset first]"
    if e.raises:
        text += "  (raises " + ", ".join(e.raises) + ")"
    return text


def annotate(ea: int, e: stdlib_kb.Entry) -> bool:
    """Repeatable function comment with the readable name and type; a comment the user wrote is kept."""
    func = ida_funcs.get_func(ea)
    if func is None:
        return False
    cur = ida_funcs.get_func_cmt(func, True) or ""
    if cur and not cur.startswith(_PREFIX + "Stdlib: "):
        return False  # someone else's comment (the user's, or the ``args 11+`` note)
    want = _PREFIX + "Stdlib: " + comment_text(e)
    if cur == want:
        return False
    return bool(ida_funcs.set_func_cmt(func, want, True))


def _param_count(ea: int) -> int | None:
    """Number of parameters of the type at ``ea`` without the ``env`` closure parameter (None: no function type)."""
    tif = types.func_tinfo(ea)
    if tif is None or not tif.is_func():
        return None
    ftd = ida_typeinf.func_type_data_t()
    if not tif.get_func_details(ftd):
        return None
    n = ftd.size()
    if n and ftd[n - 1].name == "env":
        n -= 1
    return n


def result_kind(ea: int, profile: Profile | None = None) -> Kind | None:
    """``Kind.BOOL`` / ``Kind.UNIT`` when the table says the Stdlib function at ``ea`` returns a ``bool`` / ``unit``.

    Only when the function's own prototype has the arity of the table (no prototype: no answer), so a function
    that merely shares a name, or one that returns a closure because its code takes fewer arguments than its
    type, never gets named."""
    e = entry_of(ea, profile or current_profile())
    if e is None or e.variant or e.ret not in ("bool", "unit"):
        return None
    n = _param_count(ea)
    if n is None or n != e.arity:
        return None
    return Kind.BOOL if e.ret == "bool" else Kind.UNIT
