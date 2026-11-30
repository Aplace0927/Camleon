"""Tiny pure x86-64 instruction model (WP4.1).

The IDA adapter (``src/ida/insn.py``) fills it; tests build it by hand or from ``.s`` text.
Operand order is **Intel** (destination first), mnemonics are lower-case without AT&T size
suffix, registers are canonical 64-bit names (``"r14"``, never ``"r14d"``), and ``xmmN``/``rip``
stay as they are. This module must not import ``ida_*`` (contract C1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum


class OpKind(Enum):
    REG = "reg"
    IMM = "imm"
    MEM = "mem"
    LABEL = "label"  # direct branch/call target


@dataclass(frozen=True, slots=True)
class Operand:
    """One operand. Only the fields of its ``kind`` are meaningful.

    * REG   -- ``reg`` (canonical 64-bit name).
    * IMM   -- ``imm`` (signed, sign-extended from the encoded width).
    * MEM   -- ``base``/``index``/``scale``/``disp`` (``base == "rip"`` for rip-relative);
               ``target`` is the resolved absolute address when the operand is rip-relative or
               an absolute address (``None`` otherwise).
    * LABEL -- ``target`` = absolute address of the branch/call target.
    ``size`` is the operand width in bytes (0 = unknown).
    """

    kind: OpKind
    reg: str = ""
    imm: int = 0
    base: str = ""
    index: str = ""
    scale: int = 1
    disp: int = 0
    size: int = 0
    target: int | None = None


def reg(name: str, size: int = 8) -> Operand:
    return Operand(OpKind.REG, reg=canon_reg(name), size=size)


def imm(value: int, size: int = 0) -> Operand:
    return Operand(OpKind.IMM, imm=value, size=size)


def mem(
    base: str = "", disp: int = 0, index: str = "", scale: int = 1, size: int = 0,
    target: int | None = None,
) -> Operand:  # fmt: skip
    return Operand(
        OpKind.MEM, base=canon_reg(base) if base else "",
        index=canon_reg(index) if index else "", scale=scale, disp=disp, size=size,
        target=target,
    )  # fmt: skip


def label(target: int) -> Operand:
    return Operand(OpKind.LABEL, target=target)


# --- register / mnemonic normalisation -----------------------------------------------------

_LEGACY = {
    "a": "rax", "b": "rbx", "c": "rcx", "d": "rdx",
}  # fmt: skip
_CANON: dict[str, str] = {}
for _l, _full in _LEGACY.items():
    for _n in (f"e{_l}x", f"{_l}x", f"{_l}l", f"{_l}h", f"r{_l}x"):
        _CANON[_n] = _full
for _r in ("si", "di", "bp", "sp"):
    for _n in (f"e{_r}", _r, f"{_r}l", f"r{_r}"):
        _CANON[_n] = f"r{_r}"
for _i in range(8, 16):
    for _suffix in ("", "d", "w", "b", "l"):
        _CANON[f"r{_i}{_suffix}"] = f"r{_i}"
_CANON["rip"] = "rip"
_CANON["eip"] = "rip"


def canon_reg(name: str) -> str:
    """Map any x86 GPR alias (``eax``, ``r14d``, ``sil``...) to its 64-bit name."""
    n = name.lower().lstrip("%")
    return _CANON.get(n, n)


_JCC_ALIASES = {
    "jc": "jb", "jnae": "jb", "jnc": "jae", "jnb": "jae", "jna": "jbe", "jnbe": "ja",
    "jz": "je", "jnz": "jne", "jnge": "jl", "jnl": "jge", "jng": "jle", "jnle": "jg",
    "jpe": "jp", "jpo": "jnp", "retn": "ret", "retq": "ret",
}  # fmt: skip

_JCC = frozenset({
    "ja", "jae", "jb", "jbe", "je", "jne", "jl", "jle", "jg", "jge", "js", "jns", "jo", "jno",
    "jp", "jnp", "jcxz", "jecxz", "jrcxz",
})  # fmt: skip


def canon_mnem(mnem: str) -> str:
    m = mnem.lower()
    return _JCC_ALIASES.get(m, m)


@dataclass(frozen=True, slots=True)
class Insn:
    ea: int
    size: int
    mnem: str
    operands: tuple[Operand, ...] = ()

    @property
    def end(self) -> int:
        return self.ea + self.size

    @property
    def is_call(self) -> bool:
        return self.mnem == "call"

    @property
    def is_jmp(self) -> bool:
        return self.mnem == "jmp"

    @property
    def is_jcc(self) -> bool:
        return self.mnem in _JCC

    @property
    def is_ret(self) -> bool:
        return self.mnem == "ret"

    @property
    def is_branch(self) -> bool:
        return self.is_call or self.is_jmp or self.is_jcc or self.is_ret

    @property
    def branch_target(self) -> int | None:
        """Direct target (``LABEL`` operand) of a call/jmp/jcc, else ``None``."""
        if (self.is_call or self.is_jmp or self.is_jcc) and self.operands:
            op = self.operands[0]
            if op.kind is OpKind.LABEL:
                return op.target
        return None

    def op(self, i: int) -> Operand | None:
        return self.operands[i] if i < len(self.operands) else None


def make_insn(ea: int, size: int, mnem: str, *operands: Operand) -> Insn:
    return Insn(ea, size, canon_mnem(mnem), tuple(operands))


def check_sorted(insns: Sequence[Insn]) -> bool:
    """True when ``insns`` are in strictly increasing address order (matcher precondition)."""
    return all(a.ea < b.ea for a, b in zip(insns, insns[1:], strict=False))
