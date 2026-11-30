"""Partial applications of known functions in user code (Phase 2 / S6, pure).

``let g = f a`` with ``f`` a known function of arity ``N > 1`` is not compiled to a ``caml_curryN``
block: Closure/Cmmgen *eta-expands* it into an ordinary closure ``fun x1 .. xm -> f a x1 .. xm``
(m = N - 1), allocated inline as ``[code, closinfo, (fullapp,) a.., f]`` (observed in
``s12_roots_partial``, ABI doc section 11). Block layout (``cmm_helpers.ml`` closure emission):

    arity 1   :  [fun_K,          closinfo(1, 2),            env...]
    arity m>=2:  [caml_curry<m>,  closinfo(m, 3), fun_K,     env...]     (``fun_K`` = full application)

so the block alone does not say it is a partial application; the *code* does. The wrapper
``fun_K`` of a partial application whose callee was not inlined is nothing but register
shuffling and a tail call::

    mov  rsi, rax            ; the wrapper's own parameters ...
    mov  rax, [rdi + 24]     ; ... and the captured arguments are moved into the callee's registers
    mov  rbx, rsi
    jmp  f                   ; direct tail call to the known function

:func:`analyse_eta_wrapper` proves that by symbolic execution over the register moves, and
:func:`partial_args` maps the proven wrapper onto the words of the allocated block. Small callees
are *inlined* into the wrapper body (``add3 10`` computes ``10 + a + b`` itself): nothing then
says which function was partially applied, so those blocks are left alone (correctness over
coverage). No ``ida_*`` here (contract C1).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from src.core import abi
from src.core.closinfo import decode_closinfo
from src.core.closure_calls import HelperKind, Word, WInt, WSym, parse_helper
from src.core.errors import CamleonAnalysisError
from src.core.insn import Insn, OpKind

T = TypeVar("T")

MAX_WRAPPER_INSNS = 24  # a register shuffle for <= 9 arguments; longer is not an eta wrapper


@dataclass(frozen=True, slots=True)
class EtaWrapper:
    """A proven eta wrapper: ``fun x1..xm -> target e1 .. ej x1 .. xm``.

    ``env_disps`` are the byte displacements (from the closure pointer) of the captured words
    ``e1 .. ej`` in the order the callee takes them; ``nparams`` is ``m``.
    """

    target: int
    env_disps: tuple[int, ...]
    nparams: int


def analyse_eta_wrapper(
    insns: Sequence[Insn], nparams: int, callee_arity: Callable[[int], int | None]
) -> EtaWrapper | None:
    """Is ``insns`` (a whole function) the eta wrapper of a known function, with ``nparams`` own
    parameters? ``callee_arity(entry)`` is the arity of the function at ``entry`` (``None``: not
    a known function). The wrapper gets its parameters in the first argument registers and its
    closure in the next one (ABI doc section 2)."""
    regs = abi.INT_ARG_REGS
    if not insns or len(insns) > MAX_WRAPPER_INSNS or not 1 <= nparams < len(regs):
        return None
    # symbolic register contents: ("p", i) parameter, ("env",) the closure, ("e", disp) captured word
    state: dict[str, tuple] = {regs[i]: ("p", i) for i in range(nparams)}
    state[regs[nparams]] = ("env",)
    *body, last = insns
    for ins in body:
        if ins.mnem != "mov" or len(ins.operands) != 2:
            return None
        dst, src = ins.operands
        if dst.kind is not OpKind.REG or dst.size not in (0, 8):
            return None
        if src.kind is OpKind.REG and src.size in (0, 8):
            state[dst.reg] = state.get(src.reg, ("?",))
        elif (
            src.kind is OpKind.MEM and src.size in (0, 8) and not src.index
            and state.get(src.base) == ("env",) and src.disp > 0 and src.disp % abi.WORD_SIZE == 0
        ):  # fmt: skip
            state[dst.reg] = ("e", src.disp)
        else:
            return None
    target = last.branch_target if last.is_jmp else None
    if target is None:
        return None
    n = callee_arity(target)
    if n is None or n <= nparams or n > len(regs):
        return None
    j = n - nparams  # captured arguments come first, the wrapper's own parameters after them
    got = [state.get(regs[k], ("?",)) for k in range(n)]
    if got[j:] != [("p", i) for i in range(nparams)] or any(g[0] != "e" for g in got[:j]):
        return None
    return EtaWrapper(target, tuple(g[1] for g in got[:j]), nparams)


@dataclass(frozen=True, slots=True)
class EtaBlock(Generic[T]):
    """A closure block that *may* be an eta closure: the code that runs on a full application
    (``entry``), the arity and the environment words (word ``startenv`` first) as handles."""

    entry: WSym
    arity: int
    startenv: int
    env: tuple[T, ...]


def eta_block_shape(words: Sequence[Word]) -> EtaBlock | None:
    """Split an allocated closure block (all words, header excluded) into code and environment.

    ``None`` unless it is a single-function closure of a positive arity whose code words follow
    the layout above (for arity >= 2 the first word must be ``caml_curry<arity>``).
    """
    if len(words) < 4 or not isinstance(words[0], WSym) or not isinstance(words[1], WInt):
        return None
    try:
        ci = decode_closinfo(words[1].value)
    except CamleonAnalysisError:
        return None
    if ci.arity < 1 or ci.startenv != (2 if ci.arity == 1 else 3) or ci.startenv >= len(words):
        return None
    if ci.arity == 1:
        entry = words[0]
        if parse_helper(entry.name) is not None:  # generated helpers are not user wrappers
            return None
    else:
        h = parse_helper(words[0].name)
        if h is None or h.kind is not HelperKind.CURRY or h.n != ci.arity:
            return None
        if not isinstance(words[2], WSym):
            return None
        entry = words[2]
    return EtaBlock(entry, ci.arity, ci.startenv, tuple(w.expr for w in words[ci.startenv :]))


def partial_args(block: EtaBlock[T], wrapper: EtaWrapper) -> tuple[T, ...] | None:
    """The captured arguments of the partial application, in callee order (``None`` when the
    wrapper reads a word outside the environment or the arities disagree)."""
    if wrapper.nparams != block.arity:
        return None
    out = []
    for d in wrapper.env_disps:
        k = d // abi.WORD_SIZE - block.startenv
        if not 0 <= k < len(block.env):
            return None
        out.append(block.env[k])
    return tuple(out)


__all__ = [
    "EtaBlock", "EtaWrapper", "MAX_WRAPPER_INSNS", "analyse_eta_wrapper", "eta_block_shape",
    "partial_args",
]  # fmt: skip
