"""OCaml 5 effect handlers as source constructs (Phase 2 / S5). Pure: no ``ida_*``.

What the compiler emits for ``Effect`` (ABI doc section 11, ``# Phase 2 / S5``):

* ``perform e`` allocates a ``Cont_tag`` block, then ``caml_perform(eff = rax, cont = rbx)``;
* ``Deep.continue k v`` / ``discontinue k e`` are ``Stdlib.Effect.continue`` / ``discontinue`` (calls) or,
  with flambda, their body inlined: ``caml_resume(caml_continuation_use_noexc(k), fn, v, last_fiber)`` where
  ``fn`` is the closure ``fun x -> x`` (continue) or ``fun e -> raise e`` (discontinue);
* ``Deep.match_with f x h`` / ``try_with f x h`` are ``Stdlib.Effect.match_with`` / ``try_with`` (calls) or, with
  flambda, ``caml_runstack(caml_alloc_stack(retc, exnc, effc), f, x)``; ``try_with`` is ``match_with`` with
  ``retc = fun x -> x`` and ``exnc = fun e -> raise e``;
* ``caml_reperform(eff, k, last_fiber)`` forwards an effect the handler does not match.

This module holds the parts that need no decompiler: which Stdlib function is which construct, what a tiny
closure's code does, and how a handler record reads in memory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeVar

from src.core import abi
from src.core.closinfo import decode_closinfo
from src.core.insn import Insn
from src.core.memory import MemoryReader
from src.core.patterns import norm_name

# Runtime entry points (runtime/amd64.S, runtime/fiber.c). Argument order: config/runtime_sigs.toml.
PERFORM = "caml_perform"  # (effect, cont)
REPERFORM = "caml_reperform"  # (effect, cont, last_fiber)
RESUME = "caml_resume"  # (fiber, fn, arg [, last_fiber from 5.2])
RUNSTACK = "caml_runstack"  # (fiber, fn, arg)
ALLOC_STACK = "caml_alloc_stack"  # (retc, exnc, effc) -> fiber
USE_CONT = "caml_continuation_use_noexc"  # (k) -> fiber
USE_CONT_UPDATE = "caml_continuation_use_and_update_handler_noexc"  # (k, retc, exnc, effc) -> fiber
RUNTIME_ENTRIES = frozenset({PERFORM, REPERFORM, RESUME, RUNSTACK})

# The unit that holds Deep / Shallow (``Stdlib__Effect``, as ``binding_of`` spells it on every 5.x).
STDLIB_EFFECT_UNIT = "Stdlib__Effect"
# Stdlib.Effect binding -> helper name shown. Deep and Shallow share ``discontinue_with_backtrace``.
WRAPPERS: Mapping[str, str] = {
    "continue": "CONTINUE",
    "discontinue": "DISCONTINUE",
    "discontinue_with_backtrace": "DISCONTINUE_WITH_BACKTRACE",
    "match_with": "MATCH_WITH",
    "try_with": "TRY_WITH",
    "fiber": "FIBER",
    "continue_with": "CONTINUE_WITH",
    "discontinue_with": "DISCONTINUE_WITH",
}
# The helpers a ``caml_perform`` / ``caml_reperform`` call is shown as.
H_PERFORM = "PERFORM"
H_REPERFORM = "REPERFORM"
# Phase 2 / L1: the S5 spelling of the runtime calls that are always the same construct (the exception view's
# ``protects:`` list runs before the effects pass and names them like this).
RUNTIME_DISPLAY: Mapping[str, str] = {PERFORM: H_PERFORM, REPERFORM: H_REPERFORM}

ClosureKind = Literal["identity", "raise", "other"]
_Arg = TypeVar("_Arg")
_RAISERS = frozenset({"caml_raise_exn", "caml_reraise_exn", "caml_raise_exception"})


def wrapper_helper(unit: str | None, binding: str | None) -> str | None:
    """The helper for a ``Stdlib.Effect`` function (``continue`` -> ``CONTINUE``), ``None`` for any other."""
    if unit != STDLIB_EFFECT_UNIT or binding is None:
        return None
    return WRAPPERS.get(binding)


def closure_code_kind(insns: Sequence[Insn], names: Mapping[int, str]) -> ClosureKind:
    """What a closure's code does when it is tiny: ``fun x -> x`` is one ``ret``, ``fun e -> raise e`` one
    tail call of ``caml_raise_exn`` (observed in every sample, flambda and not); anything else is ``other``."""
    if len(insns) != 1:
        return "other"
    ins = insns[0]
    if ins.is_ret:
        return "identity"
    target = ins.branch_target
    if (ins.is_call or ins.is_jmp) and target is not None and norm_name(names.get(target, "")) in _RAISERS:
        return "raise"
    return "other"


def resume_helper(fn_kind: ClosureKind, *, shallow: bool) -> str:
    """``caml_resume`` with that function: the construct it is (``CONTINUE`` ... ``RESUME_WITH``)."""
    if shallow:
        return {"identity": "CONTINUE_WITH", "raise": "DISCONTINUE_WITH"}.get(fn_kind, "RESUME_WITH")
    return {"identity": "CONTINUE", "raise": "DISCONTINUE"}.get(fn_kind, "RESUME")


def resume_view_args(
    fn_kind: ClosureKind, *, shallow: bool, continuation: _Arg, fn: _Arg, value: _Arg, handler: _Arg | None = None
) -> tuple[str, tuple[_Arg, ...]]:
    """Build the displayed resume call while retaining an unknown function in either form."""
    helper = resume_helper(fn_kind, shallow=shallow)
    args: tuple[_Arg, ...] = (continuation, fn, value) if fn_kind == "other" else (continuation, value)
    if shallow:
        if handler is None:
            raise ValueError("shallow resume requires a handler")
        args += (handler,)
    return helper, args


def handler_helper(retc: ClosureKind, exnc: ClosureKind) -> str:
    """``try_with`` is ``match_with`` with an identity value handler and a re-raising exception handler."""
    return "TRY_WITH" if retc == "identity" and exnc == "raise" else "MATCH_WITH"


@dataclass(frozen=True, slots=True)
class HandlerParts:
    """The handler closures of a ``match_with`` / ``try_with``, as names (``None``: not known)."""

    retc: str | None = None
    exnc: str | None = None
    effc: str | None = None

    def comment(self) -> str:
        """``retc = f, exnc = g, effc = h`` for the parts that are known (empty when none is)."""
        pairs = (("retc", self.retc), ("exnc", self.exnc), ("effc", self.effc))
        return ", ".join(f"{k} = {v}" for k, v in pairs if v)


def closure_code(reader: MemoryReader, closure_ea: int) -> int | None:
    """Entry code of a static closure block: word 0, or for arity > 1 the full-application word (word 2; word 0
    is ``caml_curryN``). Ref: runtime/caml/mlvalues.h closure layout, ``src.core.closinfo``."""
    try:
        code = reader.word(closure_ea)
        info = decode_closinfo(reader.word(closure_ea + abi.WORD_SIZE))
        return reader.word(closure_ea + 2 * abi.WORD_SIZE) if info.has_full_app_field else code
    except Exception:  # noqa: BLE001 - unmapped / not a closure
        return None


def record_fields(reader: MemoryReader, block_ea: int, count: int) -> list[int | None]:
    """The first ``count`` words of a static handler record (``None`` where unreadable)."""
    out: list[int | None] = []
    for i in range(count):
        try:
            out.append(reader.word(block_ea + abi.WORD_SIZE * i))
        except Exception:  # noqa: BLE001
            out.append(None)
    return out
