"""Closure calls and partial applications as ``APPLY`` / ``PARTIAL`` (WP2.4, pure).

How ocamlopt/the runtime express a call of an unknown closure (ABI doc sections 2, 4, 8;
``asmcomp/cmm_helpers.ml``):

* one argument: ``mov code, [clos]; call *code`` with the argument in the 1st and the closure in
  the 2nd OCaml argument register (``Capply [get_field_codepointer clos 0; arg; clos]``);
* ``n >= 2`` arguments: ``caml_applyN(a1 .. aN, clos)`` (``apply_function``): the closure is the
  *last* argument; it is the code of word 0 of the closure that does the real work;
* the helpers a curried closure points to: ``caml_curryN[_K]`` (``arg, clos``) allocate the next
  partial application block, ``caml_curryN_K_app`` (``arg_{K+1} .. arg_N, clos``) apply every
  remaining argument at once, ``caml_tuplifyN`` (``tuple, clos``) unpack a tupled argument.

This module decides what such a call/allocation *means*; it never imports ``ida_*``. The IDA side
(``src/modules/hexrays_closure.py``) describes ctree nodes with the small types below and turns the
answer into ``APPLY(f, x...)`` / ``PARTIAL(f, x...)`` pseudo-calls. :func:`find_closure_call_sites`
works on the instruction model of ``src.core.insn`` and tells *which* indirect calls are closure
calls (so the decompiler can be given their prototype).
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Generic, TypeVar

from src.core import abi
from src.core.closinfo import decode_closinfo
from src.core.errors import CamleonAnalysisError
from src.core.insn import Insn, OpKind
from src.core.runtime_sigs import SigTable, normalize_symbol

T = TypeVar("T")

APPLY = "APPLY"  # pseudo-function names shown in pseudocode
PARTIAL = "PARTIAL"

# Pseudo-code prototypes: ``value APPLY(value f, ...)``; variadic, so only the name matters.
PSEUDO_NAMES = (APPLY, PARTIAL)

# --- helper symbols ----------------------------------------------------------------------------

_HELPER = re.compile(
    r"^caml_(?:(?P<apply>apply)(?P<an>\d+)"
    r"|(?P<tuplify>tuplify)(?P<tn>\d+)"
    r"|(?P<curry>curry)(?P<cn>\d+)(?:_(?P<ck>\d+)(?P<app>_app)?)?)$"
)


class HelperKind(Enum):
    APPLY = "apply"  # caml_applyN(a1 .. aN, clos)
    CURRY = "curry"  # caml_curryN(arg, clos)            (K = 0)
    CURRY_K = "curry_k"  # caml_curryN_K(arg, clos), 1 <= K <= N-1
    CURRY_K_APP = "curry_k_app"  # caml_curryN_K_app(arg_{K+1} .. arg_N, clos)
    TUPLIFY = "tuplify"  # caml_tuplifyN(tuple, clos)


@dataclass(frozen=True, slots=True)
class Helper:
    """A generated closure helper: ``kind``, total arity ``n`` and the curry position ``k``."""

    kind: HelperKind
    n: int
    k: int = 0

    @property
    def nargs(self) -> int:
        """Number of arguments the helper takes *besides* the closure."""
        if self.kind is HelperKind.APPLY:
            return self.n
        if self.kind is HelperKind.CURRY_K_APP:
            return self.n - self.k
        return 1


@lru_cache(maxsize=1)
def _table() -> SigTable:
    return SigTable.load()


def parse_helper(symbol: str) -> Helper | None:
    """Classify ``symbol`` (decoration like ``@PLT``/``j_`` allowed); ``None`` if not a helper.

    Names that have the right shape but are not generated (``caml_curry2_5``, ``caml_apply0``)
    are rejected through the runtime-signature table, which encodes the generator's ranges.
    """
    name = normalize_symbol(symbol)
    m = _HELPER.match(name)
    if m is None or _table().resolve(name) is None:
        return None
    if m["apply"]:
        return Helper(HelperKind.APPLY, int(m["an"]))
    if m["tuplify"]:
        return Helper(HelperKind.TUPLIFY, int(m["tn"]))
    n = int(m["cn"])
    if m["ck"] is None:
        return Helper(HelperKind.CURRY, n)
    k = int(m["ck"])
    return Helper(HelperKind.CURRY_K_APP if m["app"] else HelperKind.CURRY_K, n, k)


# --- recognised shapes --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ApplyCall(Generic[T]):
    """``APPLY(fn, args...)``: ``fn`` applied to ``args`` in source order."""

    fn: T
    args: tuple[T, ...]


@dataclass(frozen=True, slots=True)
class PartialApp(Generic[T]):
    """``PARTIAL(fn, args...)``: ``fn`` applied to fewer arguments than its arity."""

    fn: T
    args: tuple[T, ...]


@dataclass(frozen=True, slots=True)
class Indirect:
    """Callee = the code pointer loaded from word 0 of the closure passed as last argument.

    ``proven``: the instruction-level analysis (:func:`closure_call_at`) already established that
    the closure argument register holds the very closure the code pointer came from. The
    decompiler's own argument expression is then not trusted (Hex-Rays can drop the definitions of
    a register that a call both uses as argument and, through a propagated load, as callee) and
    the closure is taken from the callee expression instead.
    """

    proven: bool = False


@dataclass(frozen=True, slots=True)
class Named:
    """Callee = a symbol (the runtime helpers above)."""

    name: str


Callee = Indirect | Named


def recognise_call(
    callee: Callee,
    args: Sequence[T],
    *,
    loaded_from: T | None = None,
    same: Callable[[T, T], bool] = operator.eq,
) -> ApplyCall[T] | PartialApp[T] | None:
    """Meaning of a call of ``callee`` with the complete argument list ``args``.

    ``args`` holds every argument in calling-convention order, closure last (arguments beyond the
    register file included: the caller reconstructs them). For :class:`Indirect`, ``loaded_from``
    is the expression whose word 0 is called and ``same`` compares it with the closure argument:
    the call is only a closure call when both denote the same value (unless ``Indirect.proven``).
    """
    if isinstance(callee, Indirect):
        if loaded_from is None or len(args) != 2:
            return None
        if callee.proven:
            return ApplyCall(loaded_from, (args[0],))
        if not same(loaded_from, args[-1]):
            return None
        return ApplyCall(args[-1], (args[0],))
    h = parse_helper(callee.name)
    if h is None or len(args) != h.nargs + 1:
        return None
    clos, rest = args[-1], tuple(args[:-1])
    match h.kind:
        case HelperKind.APPLY | HelperKind.TUPLIFY | HelperKind.CURRY_K_APP:
            return ApplyCall(clos, rest)
        case HelperKind.CURRY:
            return PartialApp(clos, rest)
        case HelperKind.CURRY_K:
            # caml_curryN_{N-1} is the last stage: it performs the full application.
            if h.k == h.n - 1:
                return ApplyCall(clos, rest)
            return PartialApp(clos, rest)
    return None


# --- partial-application blocks -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WSym:
    """A word of a block that is the address of the symbol ``name`` (``expr``: caller's handle)."""

    name: str
    expr: object = None


@dataclass(frozen=True, slots=True)
class WInt:
    """A word of a block that is the constant ``value`` (e.g. the closinfo)."""

    value: int
    expr: object = None


@dataclass(frozen=True, slots=True)
class WOther(Generic[T]):
    """Any other word; ``expr`` is the caller's handle (ctree node...)."""

    expr: T


Word = WSym | WInt | WOther


def recognise_partial_block(words: Sequence[Word]) -> PartialApp | None:
    """Is the closure block ``words`` (tag 247) the partial application built by ``caml_curryN``?

    Layouts (``cmm_helpers.ml`` ``intermediate_curry_functions``), ``m = K+1``::

        remaining arity >= 2 :  [caml_curryN_m, closinfo(arity N-m, env 3), caml_curryN_m_app, arg, clos]
        remaining arity == 1 :  [caml_curryN_m, closinfo(arity 1, env 2), arg, clos]

    Result: ``PartialApp(fn=clos, args=(arg,))``; ``fn`` is the closure the helper was entered
    with, i.e. the function (or earlier partial application) that gets one more argument.
    """
    if len(words) not in (4, 5):
        return None
    code, info = words[0], words[1]
    if not isinstance(code, WSym) or not isinstance(info, WInt):
        return None
    h = parse_helper(code.name)
    if h is None or h.kind is not HelperKind.CURRY_K:  # caml_curryN itself is never stored
        return None
    try:
        ci = decode_closinfo(info.value)
    except CamleonAnalysisError:
        return None
    # The block stores the code of the *next* stage: caml_curryN_m with m = K + 1 (K = 0 for the
    # block that caml_curryN itself allocates, whose code is caml_curryN_1).
    n, m = h.n, h.k
    if m < 1 or m > n - 1:
        return None
    if len(words) == 5:
        app = words[2]
        want = (n - m, 3)
        if not (isinstance(app, WSym) and normalize_symbol(app.name) == f"{normalize_symbol(code.name)}_app"):
            return None
    else:
        want = (1, 2)
    if (ci.arity, ci.startenv) != want or ci.arity != n - m:
        return None
    return PartialApp(_expr(words[-1]), (_expr(words[-2]),))


def _expr(w: Word):  # noqa: ANN202 - the handle type is the caller's
    return w.expr


# --- instruction-level detection of closure calls ----------------------------------------------

# Writers we know cannot make the analysis wrong are listed in the reads-only set; anything else
# that names a register as first operand is treated as a write to it (conservative).
_NO_WRITE = frozenset({"cmp", "test", "push", "bt"})
_MAX_LOOKBACK = 12  # instructions between ``mov code, [clos]`` and the call in ocamlopt output


@dataclass(frozen=True, slots=True)
class ClosureCallSite:
    """An indirect call/jump ``call *code`` whose ``code`` was loaded from the closure it passes.

    ``tail`` is true for ``jmp *code`` (a tail call). The OCaml convention then fixes the
    arguments: the argument in the 1st and the closure in the 2nd integer argument register.
    """

    ea: int
    tail: bool
    code_reg: str


def _writes(ins: Insn, reg: str) -> bool:
    if ins.mnem in _NO_WRITE or not ins.operands:
        return False
    o = ins.operands[0]
    if o.kind is OpKind.REG and o.reg == reg:
        return True
    return ins.mnem == "xchg" and len(ins.operands) > 1 and ins.operands[1].reg == reg


def closure_call_at(insns: Sequence[Insn], i: int) -> ClosureCallSite | None:
    """Is ``insns[i]`` (``call *r`` / ``jmp *r``) a one-argument closure call?

    Looks back for ``mov r, [b]`` (``b`` = a register, displacement 0) and requires that, at the
    call, the closure argument register (``abi.INT_ARG_REGS[1]``) still holds ``b``'s value
    (it is ``b`` itself or a ``mov``-copy of it) and that ``r`` was not changed since.
    """
    ins = insns[i]
    if ins.mnem not in ("call", "jmp") or not ins.operands:
        return None
    target = ins.operands[0]
    if target.kind is not OpKind.REG:
        return None
    code = target.reg
    clos_arg = abi.INT_ARG_REGS[1]
    j = i - 1
    while j >= 0 and i - j <= _MAX_LOOKBACK:
        p = insns[j]
        if p.is_branch:
            return None
        if _writes(p, code):
            break
        j -= 1
    else:
        return None
    load = insns[j]
    if load.mnem != "mov" or len(load.operands) != 2:
        return None
    src = load.operands[1]
    if src.kind is not OpKind.MEM or not src.base or src.index or src.disp != 0:
        return None
    if src.base in (abi.DOMAIN_STATE_REG, abi.ALLOC_PTR_REG, "rsp", "rbp", "rip"):
        return None
    holders = {src.base}
    for p in insns[j + 1 : i]:
        if p.is_branch:
            return None
        if _writes(p, code):
            return None
        if (
            p.mnem == "mov"
            and len(p.operands) == 2
            and p.operands[0].kind is OpKind.REG
            and p.operands[1].kind is OpKind.REG
            and p.operands[1].reg in holders
        ):
            holders.add(p.operands[0].reg)
            continue
        for r in list(holders):
            if _writes(p, r):
                holders.discard(r)
    if clos_arg not in holders:
        return None
    return ClosureCallSite(ins.ea, ins.mnem == "jmp", code)


def find_closure_call_sites(insns: Sequence[Insn]) -> list[ClosureCallSite]:
    """Every one-argument closure call (``call *r`` / tail ``jmp *r``) of a function."""
    out = []
    for i, ins in enumerate(insns):
        if ins.mnem in ("call", "jmp"):
            site = closure_call_at(insns, i)
            if site is not None:
                out.append(site)
    return out


__all__ = [
    "APPLY", "PARTIAL", "PSEUDO_NAMES", "ApplyCall", "Callee", "ClosureCallSite", "Helper",
    "HelperKind", "Indirect", "Named", "PartialApp", "WInt", "WOther", "WSym", "Word",
    "closure_call_at", "find_closure_call_sites", "parse_helper", "recognise_call",
    "recognise_partial_block",
]  # fmt: skip
