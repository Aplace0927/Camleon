"""Who set a function's prototype: Camleon or the user (WP2.1 + runtime_sigs, contract C6 spirit).

Camleon applies prototypes automatically (static closures, heap closures, call sites, runtime
helpers). A prototype the user typed by hand must survive every rerun. IDA cannot tell
(``is_userti`` is also true for what Camleon itself applied, and for the ``void __cdecl()`` that
DWARF import leaves on every function), so Camleon records what it applied:

    netnode ``$ camleon``, supval tag ``P``, index = function address,
    value = json ``{"d": <printed type>, "s": <source>}``

(one netnode, contract C9; per-address supvals avoid rewriting the json document for every
function). A function may be (re)typed automatically when

* it has no type, or only a *trivial* one (no parameters, not ``__usercall``: DWARF/Hex-Rays
  leftovers), or a type IDA only guessed (``is_userti`` false); or
* the current type is exactly what Camleon recorded, and the record's source is not ``user``
  (the explicit "Fix OCaml calling convention" action records source ``user``); or
* there is no record and the type has the exact shape of an automatic OCaml prototype
  (``value __usercall@<rax>(value aK@<reg>..., value env@<reg>)``): prototypes applied before
  this record existed.

Anything else is a user prototype and is left alone.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum

import ida_netnode

from src.ida import log, types

NETNODE_NAME = "$ camleon"  # same node as src.modules.program (contract C9)
_TAG = "P"
SOURCE_USER = "user"
SOURCE_RUNTIME = "runtime"

# printed type of a prototype made by ``src.core.proto.ocaml_prototype``
_OCAML_SHAPE = re.compile(
    r"^value __usercall@<rax>\((value (?:a\d+|env)@<\w+>(?:, value (?:a\d+|env)@<\w+>)*)?\)$"
)


@dataclass(frozen=True, slots=True)
class ProtoRecord:
    decl: str  # printed type Camleon applied
    source: str  # static | heap | entry | callsite | runtime | user


class Outcome(StrEnum):
    APPLIED = "applied"
    UNCHANGED = "unchanged"
    KEPT = "kept_user"  # a user prototype is there: left alone
    FAILED = "failed"


def _node(create: bool) -> ida_netnode.netnode | None:
    node = ida_netnode.netnode(NETNODE_NAME, 0, create)
    return node if ida_netnode.exist(node) or create else None


def get_record(ea: int) -> ProtoRecord | None:
    node = _node(False)
    raw = node.supval(ea, _TAG) if node is not None else None
    if not raw:
        return None
    try:
        d = json.loads(bytes(raw).decode("utf-8"))
        return ProtoRecord(str(d["d"]), str(d["s"]))
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return None


def set_record(ea: int, decl: str, source: str) -> None:
    node = _node(True)
    assert node is not None
    node.supset(ea, json.dumps({"d": decl, "s": source}, separators=(",", ":")).encode(), _TAG)


def del_record(ea: int) -> None:
    node = _node(False)
    if node is not None:
        node.supdel(ea, _TAG)


def all_records() -> dict[int, ProtoRecord]:
    """Every recorded prototype (for tests and diagnostics)."""
    node = _node(False)
    out: dict[int, ProtoRecord] = {}
    if node is None:
        return out
    idx = node.supfirst(_TAG)
    while idx not in (None, -1, 0xFFFFFFFFFFFFFFFF):
        rec = get_record(idx)
        if rec is not None:
            out[idx] = rec
        idx = node.supnext(idx, _TAG)
    return out


def may_overwrite(ea: int, current: str | None = None) -> tuple[bool, str]:
    """May Camleon replace the type at ``ea`` automatically? ``(answer, reason)``."""
    tif = types.func_tinfo(ea)
    if tif is None:
        return True, "no type"
    if not types.is_user_type(ea):
        return True, "guessed type"
    if types.is_trivial_func_type(tif):
        return True, "trivial type"
    cur = current if current is not None else str(tif)
    rec = get_record(ea)
    if rec is not None:
        if rec.source == SOURCE_USER:
            return False, "set by the user through Camleon"
        if cur == rec.decl:
            return True, "unchanged since Camleon applied it"
        return False, "changed by the user after Camleon applied it"
    if _OCAML_SHAPE.match(cur):
        return True, "legacy Camleon prototype"
    return False, "user prototype"


def apply_guarded(ea: int, decl: str, source: str, *, force: bool = False) -> Outcome:
    """Apply the prototype ``decl`` at ``ea`` unless that would clobber a user prototype.

    ``force`` (explicit user action) always applies. The applied type is recorded with
    ``source``; ``source == "user"`` marks it as never to be touched automatically.
    """
    want = types.decl_text(decl)
    if want is None:
        return Outcome.FAILED
    cur = types.type_text(ea)
    if cur == want:
        if force or get_record(ea) is None:
            set_record(ea, cur, source)
        return Outcome.UNCHANGED
    if not force:
        ok, why = may_overwrite(ea, cur or None)
        if not ok:
            log.debug(f"keeping {log.fmt_ea(ea)}: {why} ({cur})")
            return Outcome.KEPT
    if not types.set_func_prototype(ea, decl):
        return Outcome.FAILED
    set_record(ea, types.type_text(ea) or want, source)
    return Outcome.APPLIED
