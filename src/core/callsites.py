"""Argument counts of direct calls ``call camlX.f`` / ``jmp camlX.f`` (WP2.1, arity source 3).

ocamlopt calls a known function with its arguments in ``INT_ARG_REGS`` order (the closure
environment, when the callee has one, is simply the next slot). At a call site the number of
argument registers *written* in the block before the call is therefore a lower bound of the
callee's slot count: an argument that is already in place (``f x`` with ``x`` in ``rax``)
leaves no trace. Taking the maximum over all sites of a callee gives its slot count whenever
at least one site moves its last argument.

A register only counts when its last write in the block is *not* read again before the call
(otherwise it is a scratch temporary: ``mov rdi,[rax]; add rdi,2; mov rax,rdi; call f``).
The scan stops at the previous call/jump/return and at a branch target (unknown predecessor).
Arguments 11+ are stores to ``Caml_state->extra_params`` and are counted too.

Pure: no ``ida_*``. Ref: asmcomp/amd64/proc.ml loc_arguments, ABI doc section 2.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.core import abi
from src.core.insn import Insn, OpKind

_ARG_INDEX = {r: i for i, r in enumerate(abi.INT_ARG_REGS)}

# first operand is only written (never read)
_WRITE_ONLY = frozenset({
    "mov", "lea", "movzx", "movsx", "movsxd", "movabs", "pop", "movq", "movd", "cvttsd2si",
    "cvtsi2sd", "setb", "setl", "sete", "setne", "setg", "setle", "setge", "seta", "setbe",
})  # fmt: skip
# no destination: every operand is read
_READ_ONLY = frozenset({"cmp", "test", "push", "nop", "ucomisd", "comisd", "bt"})


def _regs_of_mem(op) -> set[str]:  # type: ignore[no-untyped-def]
    return {r for r in (op.base, op.index) if r}


def defs_uses(ins: Insn) -> tuple[set[str], set[str]]:
    """General registers ``(written, read)`` by ``ins`` (explicit operands plus a few implicit)."""
    defs: set[str] = set()
    uses: set[str] = set()
    ops = ins.operands
    m = ins.mnem
    for k, op in enumerate(ops):
        if op.kind is OpKind.MEM:
            uses |= _regs_of_mem(op)
        elif op.kind is OpKind.REG:
            if k == 0 and m not in _READ_ONLY:
                defs.add(op.reg)
                if m not in _WRITE_ONLY:
                    uses.add(op.reg)
            else:
                uses.add(op.reg)
    if m in ("xor", "sub") and len(ops) == 2 and ops[0].kind is ops[1].kind is OpKind.REG:
        if ops[0].reg == ops[1].reg:  # zeroing idiom
            uses.discard(ops[0].reg)
    if m == "xchg" and len(ops) == 2 and ops[1].kind is OpKind.REG:
        defs.add(ops[1].reg)
    if m in ("cqo", "cdq", "cwd"):
        defs.add("rdx")
        uses.add("rax")
    if m in ("idiv", "div", "mul") or (m == "imul" and len(ops) == 1):
        defs |= {"rax", "rdx"}
        uses |= {"rax", "rdx"}
    return defs, uses


def branch_targets(insns: Sequence[Insn]) -> set[int]:
    """Addresses that are the target of a jump or conditional jump inside ``insns``."""
    out: set[int] = set()
    for ins in insns:
        if ins.is_jmp or ins.is_jcc:
            t = ins.branch_target
            if t is not None:
                out.add(t)
    return out


@dataclass(frozen=True, slots=True)
class CallSite:
    ea: int
    target: int
    nargs: int  # lower bound of the callee's argument slots (0 = nothing visibly set)
    tail: bool  # ``jmp`` (tail call)


def count_args(
    insns: Sequence[Insn], i: int, targets: set[int], profile: abi.Profile | None = None
) -> int:
    """Argument slots visibly set before the call/jump at index ``i`` (see module docstring)."""
    prof = profile or abi.DEFAULT_PROFILE
    ds = prof.domain_state
    seen_def: set[str] = set()
    uses_after: set[str] = set()
    slots = 0
    j = i - 1
    while j >= 0:
        ins = insns[j]
        if ins.is_branch:
            break
        defs, uses = defs_uses(ins)
        for r in defs:
            if r in _ARG_INDEX and r not in seen_def:
                seen_def.add(r)
                if r not in uses_after:
                    slots = max(slots, _ARG_INDEX[r] + 1)
        # ``mov [r14 + extra_params + 8k], reg``: argument 11 + k
        o0 = ins.op(0)
        if (
            ins.mnem == "mov"
            and o0 is not None
            and o0.kind is OpKind.MEM
            and o0.base == abi.DOMAIN_STATE_REG
            and not o0.index
            and ds.extra_params <= o0.disp < ds.extra_params + abi.NUM_EXTRA_PARAMS * abi.WORD_SIZE
        ):
            k = (o0.disp - ds.extra_params) // abi.WORD_SIZE
            slots = max(slots, len(abi.INT_ARG_REGS) + k + 1)
        uses_after |= uses
        if ins.ea in targets:
            break
        j -= 1
    return slots


def find_call_sites(
    insns: Sequence[Insn],
    is_function_start: Callable[[int], bool],
    profile: abi.Profile | None = None,
) -> list[CallSite]:
    """Direct calls and tail jumps to function entry points, with their visible argument count."""
    targets = branch_targets(insns)
    out: list[CallSite] = []
    for i, ins in enumerate(insns):
        if not (ins.is_call or ins.is_jmp):
            continue
        t = ins.branch_target
        if t is None or not is_function_start(t):
            continue
        out.append(CallSite(ins.ea, t, count_args(insns, i, targets, profile), ins.is_jmp))
    return out
