"""Decode IDA instructions into the pure model of ``src.core.insn`` (WP4.1).

Read-only: never mutates the IDB. Operand order is Intel (as IDA), registers are normalised to
their 64-bit names, immediates are sign-extended from the encoded width, direct branches/calls
carry their absolute target, and rip-relative / absolute memory operands carry the resolved
address in ``Operand.target``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import ida_bytes
import ida_funcs
import ida_idaapi
import ida_idp
import ida_lines
import ida_name
import ida_ua
import idautils

from src.core.insn import Insn, Operand, OpKind, canon_mnem, canon_reg

# ida_ua dtype_t -> operand width in bytes (dt_byte..dt_qword; 16-byte vector types).
_DTYPE_SIZE = {
    ida_ua.dt_byte: 1, ida_ua.dt_word: 2, ida_ua.dt_dword: 4, ida_ua.dt_float: 4,
    ida_ua.dt_double: 8, ida_ua.dt_qword: 8, ida_ua.dt_byte16: 16,
}  # fmt: skip

_BRACKET = re.compile(r"\[(.*)\]")
_TERM = re.compile(r"^([a-z][a-z0-9]*)(?:\*(\d))?$")
_GPR64 = frozenset(
    {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "rip"}
    | {f"r{i}" for i in range(8, 16)}
)  # fmt: skip


def _signed(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def _mem_regs(text: str) -> tuple[str, str, int]:
    """(base, index, scale) parsed from IDA's operand text, e.g. ``[rbx+rax*4-4]``."""
    m = _BRACKET.search(text)
    if not m:
        return "", "", 1
    base = index = ""
    scale = 1
    for term in re.split(r"[+-]", m.group(1)):
        t = _TERM.match(term.strip().lower())
        if not t:
            continue
        r = canon_reg(t.group(1))
        if r not in _GPR64:
            continue
        if t.group(2):  # reg*scale -> index
            index, scale = r, int(t.group(2))
        elif not base:
            base = r
        elif not index:
            index = r
    return base, index, scale


def _operand(ea: int, op: ida_ua.op_t) -> Operand | None:
    size = _DTYPE_SIZE.get(op.dtype, 0)
    t = op.type
    if t == ida_ua.o_reg:
        name = ida_idp.get_reg_name(op.reg, size if size in (1, 2, 4, 8) else 8) or ""
        return Operand(OpKind.REG, reg=canon_reg(name), size=size)
    if t == ida_ua.o_imm:
        bits = 8 * (size or 8)
        return Operand(OpKind.IMM, imm=_signed(op.value, bits), size=size)
    if t in (ida_ua.o_near, ida_ua.o_far):
        return Operand(OpKind.LABEL, target=op.addr)
    if t == ida_ua.o_mem:  # absolute or rip-relative: IDA resolves it into op.addr
        return Operand(OpKind.MEM, size=size, target=op.addr)
    if t in (ida_ua.o_phrase, ida_ua.o_displ):
        text = ida_lines.tag_remove(ida_ua.print_operand(ea, op.n) or "")
        base, index, scale = _mem_regs(text)
        disp = _signed(op.addr, 64) if t == ida_ua.o_displ else 0
        return Operand(
            OpKind.MEM, base=base, index=index, scale=scale, disp=disp, size=size
        )
    return None


def decode_insn(ea: int) -> Insn | None:
    """Decode the instruction at ``ea`` (``None`` if it is not code)."""
    insn = ida_ua.insn_t()
    if ida_ua.decode_insn(insn, ea) <= 0:
        return None
    ops: list[Operand] = []
    for op in insn.ops:
        if op.type == ida_ua.o_void:
            break
        o = _operand(ea, op)
        if o is None:
            # Unmodelled operand kind (e.g. o_idpspec): keep arity with an empty memory operand.
            o = Operand(OpKind.MEM, size=_DTYPE_SIZE.get(op.dtype, 0))
        ops.append(o)
    mnem = canon_mnem(ida_ua.print_insn_mnem(ea) or "")
    return Insn(ea, insn.size, mnem, tuple(ops))


def decode_function(func_ea: int) -> list[Insn]:
    """All instructions of the function (every chunk), sorted by address."""
    out: list[Insn] = []
    for ea in sorted(idautils.FuncItems(func_ea)):
        ins = decode_insn(ea)
        if ins is not None:
            out.append(ins)
    return out


def decode_range(start_ea: int, end_ea: int) -> list[Insn]:
    """All code items in ``[start_ea, end_ea)`` (e.g. a whole compilation unit)."""
    out: list[Insn] = []
    for ea in idautils.Heads(start_ea, end_ea):
        if not ida_bytes.is_code(ida_bytes.get_flags(ea)):
            continue
        ins = decode_insn(ea)
        if ins is not None:
            out.append(ins)
    return out


def _resolve_thunk(ea: int) -> int:
    f = ida_funcs.get_func(ea)
    if f is not None and f.flags & ida_funcs.FUNC_THUNK:
        target = ida_funcs.calc_thunk_func_target(f)
        if isinstance(target, tuple):
            target = target[0]
        if target not in (None, ida_idaapi.BADADDR):
            return target
    return ea


resolve_thunk = _resolve_thunk  # public name for other modules


def callee_names(insns: Iterable[Insn]) -> dict[int, str]:
    """``ea -> name`` for every direct branch target / resolved memory address in ``insns``.

    Thunks (PLT stubs) are mapped to the name of the function they jump to when IDA knows it,
    otherwise to their own name. Addresses without a name are omitted.
    """
    names: dict[int, str] = {}
    for ins in insns:
        for op in ins.operands:
            ea = op.target
            if ea is None or ea in names:
                continue
            n = ida_name.get_name(_resolve_thunk(ea)) or ida_name.get_name(ea)
            if n:
                names[ea] = n
    return names


def decode_with_names(func_ea: int) -> tuple[list[Insn], dict[int, str]]:
    insns: Sequence[Insn] = decode_function(func_ea)
    return list(insns), callee_names(insns)
