"""What does an OCaml function return? bool / unit, proven from its instructions (Phase 2 / S9). Pure.

``ret`` (and a tail ``jmp`` to another function) is preceded by the instruction that put the result
in ``rax``. This module follows ``rax`` backwards from every return point, through the basic blocks
(the value is the union over the predecessors), and keeps what it can name:

* an immediate (``mov eax, 1``): a candidate ``Val_false`` / ``Val_unit`` / ``Val_true`` / int, **not**
  a proof by itself (``1`` is also the int 0);
* the result of a call to a runtime primitive of :mod:`src.core.values` (``caml_string_equal``, also
  through ``caml_c_call``), or to another function the caller can classify (``callee_kind``);
* an inline comparison tagged on the spot (``setcc al; movzx eax, al; lea rax, [rax+rax+1]``, or
  ``sal`` + ``inc``): a bool.

A function is **bool** when every return is a bool result or an immediate 1 / 3 and at least one is a
bool result; **unit** when every return is a unit result or the immediate 1 and at least one is a unit
result. Anything else (an unknown origin, an indirect jump, a function that never returns) is None:
we never guess. Ref: asmcomp/amd64/emit.mlp (Iintop / Icomp: ``setcc``, ``Itag``), asmcomp/cmm_helpers.ml
(``tag_int``: ``2n+1``), runtime/amd64.S (``caml_c_call``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.core import abi, values
from src.core.callsites import defs_uses
from src.core.insn import Insn, OpKind
from src.core.patterns import norm_name
from src.core.values import Kind

_PRESERVING = (
    "caml_call_gc", "caml_call_realloc_stack", "caml_alloc1", "caml_alloc2", "caml_alloc3", "caml_allocN",
)  # fmt: skip
_C_CALLS = ("caml_c_call", "caml_c_call_stack_args")
_MOVZX = frozenset({"movzx", "movzb", "movzbq", "movzbl", "movzbw"})
_SHL = frozenset({"shl", "sal", "salq", "shlq", "sall", "shll"})
_INC = frozenset({"inc", "incq", "incl"})
_MAX_DEPTH = 200  # chained basic blocks followed before giving up

CalleeKind = Callable[[int, str], Kind | None]


@dataclass(frozen=True, slots=True)
class Item:
    """One possible origin of ``rax``: ``kind`` is imm / call / raw01 / raw02 / bool / not / unk."""

    kind: str
    a: int = 0  # imm: value; call: target address
    name: str = ""  # call: normalised callee name
    src: frozenset = frozenset()  # not: the origins of the negated operand


UNK = Item("unk")
_RAW01, _RAW02, _BOOL = Item("raw01"), Item("raw02"), Item("bool")


def _imm(v: int) -> Item:
    return Item("imm", v & abi.WORD_MASK)


class _Flow:
    def __init__(self, insns: Sequence[Insn], names: dict[int, str]) -> None:
        self.insns = insns
        self.names = names
        self.index = {ins.ea: i for i, ins in enumerate(insns)}
        self.jumpers: dict[int, list[int]] = {}
        for i, ins in enumerate(insns):
            if (ins.is_jmp or ins.is_jcc) and (t := ins.branch_target) is not None and t in self.index:
                self.jumpers.setdefault(t, []).append(i)
        self._memo: dict[tuple[str, int], frozenset[Item]] = {}
        self._busy: set[tuple[str, int]] = set()
        self._depth = 0

    # value of ``reg`` just before ``insns[p]`` --------------------------------------------------
    def before(self, reg: str, p: int) -> frozenset[Item]:
        key = (reg, p)
        if key in self._memo:
            return self._memo[key]
        if key in self._busy:
            return frozenset()  # a loop: the other paths decide (least fixed point of the union)
        if self._depth > _MAX_DEPTH:
            return frozenset({UNK})
        self._busy.add(key)
        self._depth += 1
        try:
            res = self._before(reg, p)
        finally:
            self._depth -= 1
            self._busy.discard(key)
        self._memo[key] = res
        return res

    def _before(self, reg: str, p: int) -> frozenset[Item]:
        insns = self.insns
        while True:
            if p <= 0:
                parts: set[Item] = {UNK}  # the entry: a parameter (rax is the first argument)
                for q in self.jumpers.get(insns[0].ea, []):
                    parts |= self.before(reg, q)
                return frozenset(parts)
            if insns[p].ea in self.jumpers:  # a jump target: every predecessor counts
                parts = set()
                for q in self.jumpers[insns[p].ea]:
                    parts |= self.before(reg, q)
                prev = insns[p - 1]
                if not (prev.is_jmp or prev.is_ret):
                    eff = self.effect(reg, p - 1)
                    parts |= eff if eff is not None else self.before(reg, p - 1)
                return frozenset(parts)
            eff = self.effect(reg, p - 1)
            if eff is not None:
                return eff
            p -= 1

    # what ``insns[q]`` does to ``reg``: None = nothing -----------------------------------------------
    def effect(self, reg: str, q: int) -> frozenset[Item] | None:
        ins = self.insns[q]
        if ins.is_call:
            t = ins.branch_target
            name = norm_name(self.names.get(t, "")) if t is not None else ""
            if name.startswith(_PRESERVING):
                return None
            if reg != abi.RETURN_REG:
                return frozenset({UNK})  # OCaml calls clobber every register
            if name in _C_CALLS and q > 0:
                loaded = self._loaded_function(q - 1)
                return frozenset({Item("call", loaded[0], loaded[1])}) if loaded else frozenset({UNK})
            return frozenset({Item("call", t or 0, name)})
        if ins.is_branch:
            return None
        defs, _ = defs_uses(ins)
        if reg not in defs:
            return None
        return self._define(reg, q)

    def _loaded_function(self, q: int) -> tuple[int, str] | None:
        """``mov/lea rax, f`` right before ``call caml_c_call``: (address, name of f)."""
        ins = self.insns[q]
        o0, o1 = ins.op(0), ins.op(1)
        if ins.mnem not in ("mov", "lea") or o0 is None or o0.kind is not OpKind.REG or o0.reg != abi.RETURN_REG:
            return None
        if o1 is None or o1.kind not in (OpKind.MEM, OpKind.IMM):
            return None
        ea = o1.target if o1.kind is OpKind.MEM else o1.imm
        return None if ea is None else (ea, norm_name(self.names.get(ea, "")))

    def _define(self, reg: str, q: int) -> frozenset[Item]:
        ins = self.insns[q]
        m, o1 = ins.mnem, ins.op(1)
        if m == "mov" and o1 is not None:
            if o1.kind is OpKind.IMM:
                return frozenset({_imm(o1.imm)})
            if o1.kind is OpKind.REG:
                return self.before(o1.reg, q)
            return frozenset({UNK})
        if m == "sub" and o1 is not None and o1.kind is OpKind.REG and o1.reg != reg:
            if self.before(reg, q) == frozenset({_imm(4)}):  # ``not x`` = 4 - x on tagged bools (cmm_helpers.ml Cnot)
                return frozenset({Item("not", src=self.before(o1.reg, q))})
            return frozenset({UNK})
        if m == "xor" and o1 is not None and o1.kind is OpKind.REG and o1.reg == reg:
            return frozenset({_imm(0)})
        if m.startswith("set"):
            return frozenset({_RAW01})
        if m in _MOVZX and o1 is not None and o1.kind is OpKind.REG:
            return self.before(o1.reg, q)
        if m in _SHL and o1 is not None and o1.kind is OpKind.IMM and o1.imm == 1:
            return self._step(self.before(reg, q), {_RAW01: _RAW02})
        if m == "add" and o1 is not None and o1.kind is OpKind.REG and o1.reg == reg:
            return self._step(self.before(reg, q), {_RAW01: _RAW02})
        if m in _INC:
            return self._step(self.before(reg, q), {_RAW02: _BOOL})
        if m in ("add", "or") and o1 is not None and o1.kind is OpKind.IMM and o1.imm == 1:
            return self._step(self.before(reg, q), {_RAW02: _BOOL})
        if m == "lea" and o1 is not None and o1.kind is OpKind.MEM:
            return self._lea(o1, q)
        return frozenset({UNK})

    @staticmethod
    def _step(src: frozenset[Item], table: dict[Item, Item]) -> frozenset[Item]:
        return frozenset(table.get(i, UNK) for i in src) if src else frozenset()

    def _lea(self, mem, q: int) -> frozenset[Item]:  # type: ignore[no-untyped-def]
        """``lea r, [x + x + 1]`` / ``[x*2 + 1]`` (tag a 0/1), ``[x + x]`` / ``[x*2]`` (double it),
        ``[x + 1]`` (tag a 0/2)."""
        r = mem.index or mem.base
        if mem.size not in (0, abi.WORD_SIZE, 4) or not r:
            return frozenset({UNK})
        if mem.base and mem.index and mem.base == mem.index and mem.scale == 1:
            double = True
        elif not mem.base and mem.index and mem.scale == 2:
            double = True
        elif mem.base and not mem.index:
            double = False
        else:
            return frozenset({UNK})
        src = self.before(r, q)
        if double and mem.disp == 1:
            return self._step(src, {_RAW01: _BOOL})
        if double and mem.disp == 0:
            return self._step(src, {_RAW01: _RAW02})
        if not double and mem.disp == 1:
            return self._step(src, {_RAW02: _BOOL})
        return frozenset({UNK})


def return_origins(insns: Sequence[Insn], names: dict[int, str]) -> list[frozenset[Item]] | None:
    """Origin of ``rax`` at every return point (None: the function cannot be analysed)."""
    flow = _Flow(insns, names)
    out: list[frozenset[Item]] = []
    for i, ins in enumerate(insns):
        if ins.is_ret:
            out.append(flow.before(abi.RETURN_REG, i))
        elif ins.is_jmp:
            t = ins.branch_target
            if t is None:
                return None  # an indirect jump (jump table / closure tail call): do not guess
            if t in flow.index:
                continue
            name = norm_name(names.get(t, ""))
            if name in values.NORETURN_CALLEES:
                continue
            if name in _C_CALLS or name.startswith(_PRESERVING):
                return None
            out.append(frozenset({Item("call", t, name)}))
    return out


def classify(insns: Sequence[Insn], names: dict[int, str], callee_kind: CalleeKind | None = None) -> Kind | None:
    """``Kind.BOOL`` / ``Kind.UNIT`` when every return of the function is proven, else None."""
    origins = return_origins(insns, names)
    if not origins:
        return None
    entry = insns[0].ea
    imms: set[int] = set()

    def resolve(items: frozenset[Item]) -> set[Kind] | None:
        """The kinds of the proven results among ``items`` (None: one of them is unknown)."""
        if not items:
            return None
        kinds: set[Kind] = set()
        for it in items:
            if it.kind == "imm":
                imms.add(it.a)
            elif it.kind == "bool":
                kinds.add(Kind.BOOL)
            elif it.kind == "not":  # 4 - x of a bool is a bool (of anything else it is arithmetic)
                if resolve(it.src) != {Kind.BOOL}:
                    return None
                kinds.add(Kind.BOOL)
            elif it.kind == "call":
                if it.a == entry:
                    continue  # self-recursion: the other returns decide (least fixed point)
                k = values.prim_kind(it.name) if it.name else None
                if k is None and callee_kind is not None and it.a:
                    k = callee_kind(it.a, it.name)
                if k is None:
                    return None
                kinds.add(k)
            else:
                return None
        return kinds

    found: set[Kind] = set()
    for items in origins:
        ks = resolve(items)
        if ks is None:
            return None
        found |= ks
    if len(found) != 1:
        return None
    kind = next(iter(found))
    allowed = {abi.VAL_FALSE, abi.VAL_TRUE} if kind is Kind.BOOL else {abi.VAL_UNIT}
    return kind if imms <= allowed else None
