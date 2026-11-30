"""Runtime-plumbing classification of basic blocks and the rewrite plan for the clean view (WP4.2/4.4).

Pure (contract C1): works on the ``Insn`` model of ``src.core.insn`` and the ``Match`` records of
``src.core.patterns``; the IDA side (``src/modules/gc_blocks.py``) feeds it basic blocks from
``ida_gdl.FlowChart`` and ``src/modules/hexrays_gc.py`` executes the :class:`RewritePlan` on
Hex-Rays microcode.

Three layers:

* :func:`classify_blocks` -- a :class:`BlockKind` for each basic block. ``MAIN`` is user logic;
  the others are runtime scaffolding emitted by ``ocamlopt`` (``asmcomp/amd64/emit.mlp``:
  ``call_gc_sites``, ``bound_error_sites``, fundecl stack check, ``Lpushtrap`` handlers).
* :func:`plumbing_ranges` -- address ranges *inside* MAIN blocks that are plumbing (allocation
  sequences, polls, stack checks, ``try`` push/pop).
* :func:`make_plan` -- which machine instructions disappear from the decompilation, which
  allocation headers become ``CAML_ALLOC(wosize, tag)`` and how ``try`` handlers and
  ``raise_notrace`` are rendered. :func:`raise_targets` is the exception-region analysis it uses.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from src.core import abi
from src.core.insn import Insn, OpKind
from src.core.patterns import Kind, Match
from src.core.patterns import _NO_DEF as _NO_DEF_MNEMS

# Helper names shown in the pseudocode (valid C-like identifiers; see hexrays_gc.py).
H_ALLOC = "CAML_ALLOC"
H_TRY_BEGIN = "CAML_TRY_BEGIN"
H_TRY_END = "CAML_TRY_END"
H_RAISE_NOTRACE = "CAML_RAISE_NOTRACE"


class BlockKind(StrEnum):
    MAIN = "main"
    GC_SLOWPATH = "gc_slowpath"
    STACK_OVERFLOW = "stack_overflow"
    BOUND_ERROR = "bound_error"
    EXN_HANDLER = "exn_handler"


class PlumbingKind(StrEnum):
    ALLOC = "alloc"
    POLL = "poll"
    STACK_CHECK = "stack_check"
    TRY_PUSH = "try_push"
    TRY_POP = "try_pop"
    RAISE_NOTRACE = "raise_notrace"


@dataclass(frozen=True, slots=True)
class Block:
    """A basic block ``[start, end)``; ``succs`` are the start addresses of its successors."""

    start: int
    end: int
    succs: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Plumbing:
    kind: PlumbingKind
    start_ea: int
    end_ea: int  # exclusive


# --- blocks from a bare instruction list (tests / fallback) -------------------------------------


def blocks_from_insns(insns: Sequence[Insn], extra_leaders: Iterable[int] = ()) -> list[Block]:
    """Split ``insns`` (ea-sorted) into basic blocks at branch targets and after branches."""
    if not insns:
        return []
    eas = {i.ea for i in insns}
    leaders = {insns[0].ea} | {t for t in extra_leaders if t in eas}
    for k, ins in enumerate(insns):
        t = ins.branch_target
        if (ins.is_jmp or ins.is_jcc) and t in eas:
            leaders.add(t)  # type: ignore[arg-type]
        if (ins.is_jmp or ins.is_jcc or ins.is_ret) and k + 1 < len(insns):
            leaders.add(insns[k + 1].ea)
    starts = sorted(leaders)
    out: list[Block] = []
    for n, s in enumerate(starts):
        e = starts[n + 1] if n + 1 < len(starts) else insns[-1].end
        last = next(i for i in reversed(insns) if i.ea < e and i.ea >= s)
        succs: list[int] = []
        t = last.branch_target
        if (last.is_jmp or last.is_jcc) and t in eas:
            succs.append(t)  # type: ignore[arg-type]
        falls = not (last.is_jmp or last.is_ret)
        if falls and n + 1 < len(starts):
            succs.append(starts[n + 1])
        out.append(Block(s, e, tuple(succs)))
    return out


# --- classification -------------------------------------------------------------------------


def _by_kind(matches: Iterable[Match]) -> dict[Kind, list[Match]]:
    d: dict[Kind, list[Match]] = {}
    for m in matches:
        d.setdefault(m.kind, []).append(m)
    return d


def classify_blocks(
    insns: Sequence[Insn], matches: Sequence[Match], block_ranges: Sequence[Block]
) -> dict[int, BlockKind]:
    """``block start -> BlockKind`` for every block in ``block_ranges``.

    A block is runtime scaffolding when it *starts* with the tail the matchers recognise:
    ``call caml_call_gc; jmp back`` (GC_SLOWPATH), ``push n; call caml_call_realloc_stack;
    pop r10; jmp back`` (STACK_OVERFLOW), ``call caml_ml_array_bound_error`` (BOUND_ERROR), or when
    it begins at the handler address of a TRY_PUSH (EXN_HANDLER). Everything else is MAIN.
    """
    k = _by_kind(matches)
    starts_gc = {m.start_ea for m in k.get(Kind.GC_SLOWPATH, ())}
    starts_ovf = {m.start_ea for m in k.get(Kind.STACK_REALLOC, ())}
    starts_bnd = {m.start_ea for m in k.get(Kind.BOUND_ERROR, ())}
    handlers = {m.params["handler"] for m in k.get(Kind.TRY_PUSH, ())}
    out: dict[int, BlockKind] = {}
    for b in block_ranges:
        kind = BlockKind.MAIN
        if b.start in handlers:
            kind = BlockKind.EXN_HANDLER
        elif b.start in starts_gc:
            kind = BlockKind.GC_SLOWPATH
        elif b.start in starts_ovf:
            kind = BlockKind.STACK_OVERFLOW
        elif b.start in starts_bnd:
            kind = BlockKind.BOUND_ERROR
        out[b.start] = kind
    return out


_PLUMBING_OF = {
    Kind.ALLOC_INLINE: PlumbingKind.ALLOC,
    Kind.ALLOC_CALL: PlumbingKind.ALLOC,
    Kind.POLL: PlumbingKind.POLL,
    Kind.STACK_CHECK: PlumbingKind.STACK_CHECK,
    Kind.TRY_PUSH: PlumbingKind.TRY_PUSH,
    Kind.TRY_POP: PlumbingKind.TRY_POP,
    Kind.RAISE_NOTRACE: PlumbingKind.RAISE_NOTRACE,
}


def plumbing_ranges(matches: Iterable[Match]) -> list[Plumbing]:
    """Address ranges of runtime plumbing that lives inside MAIN blocks (sorted by start)."""
    out = [
        Plumbing(_PLUMBING_OF[m.kind], m.start_ea, m.end_ea)
        for m in matches
        if m.kind in _PLUMBING_OF
    ]
    out.sort(key=lambda p: (p.start_ea, p.kind.value))
    return out


# --- exception regions ----------------------------------------------------------------------


def raise_targets(
    insns: Sequence[Insn], matches: Sequence[Match], blocks: Sequence[Block]
) -> dict[int, int | None]:
    """For every RAISE_NOTRACE: handler address of the innermost enclosing ``try``, else ``None``.

    Walks the CFG from the entry carrying the stack of active handlers (TRY_PUSH pushes its
    handler, TRY_POP pops). The handler block itself is entered with the stack as it was before
    the push (``raise`` already restored ``rsp`` and popped the handler record). If paths disagree
    the result is ``None`` (= propagate to the dynamic handler, always correct).
    """
    if not blocks:
        return {}
    k = _by_kind(matches)
    events: dict[int, tuple[str, int | None]] = {}
    for m in k.get(Kind.TRY_PUSH, ()):
        events[m.start_ea] = ("push", m.params["handler"])
    for m in k.get(Kind.TRY_POP, ()):
        events[m.start_ea] = ("pop", None)
    raises = {m.start_ea for m in k.get(Kind.RAISE_NOTRACE, ())}
    for ea in raises:
        events[ea] = ("raise", None)
    by_start = {b.start: b for b in blocks}
    starts = sorted(by_start)

    def block_of(ea: int) -> Block | None:
        lo, hi = 0, len(starts)
        while lo < hi:
            mid = (lo + hi) // 2
            if starts[mid] <= ea:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return None
        b = by_start[starts[lo - 1]]
        return b if ea < b.end else None

    result: dict[int, int | None] = {}
    max_depth = len(k.get(Kind.TRY_PUSH, ())) + 1
    seen: set[tuple[int, tuple[int, ...]]] = set()
    work: list[tuple[int, tuple[int, ...]]] = [(blocks[0].start, ())]
    ev_eas = sorted(events)
    while work:
        start, stack = work.pop()
        if (start, stack) in seen or start not in by_start:
            continue
        seen.add((start, stack))
        b = by_start[start]
        for ea in ev_eas:
            if ea < b.start:
                continue
            if ea >= b.end:
                break
            what, handler = events[ea]
            if what == "push":
                hb = block_of(handler)  # type: ignore[arg-type]
                if hb is not None:
                    work.append((hb.start, stack))
                if len(stack) < max_depth:
                    stack = (*stack, handler)  # type: ignore[arg-type]
            elif what == "pop":
                stack = stack[:-1]
            else:  # raise_notrace
                tgt = stack[-1] if stack else None
                if ea in result and result[ea] != tgt:
                    result[ea] = None
                else:
                    result.setdefault(ea, tgt)
        for s in b.succs:
            work.append((s, stack))
    for ea in raises:
        result.setdefault(ea, None)  # unreachable in the CFG: propagate
    return result


# --- rewrite plan for the decompiler view ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class AllocStore:
    """One block of an allocation: its header store ``mov [reg-8], hdr`` goes away and a
    ``kr = CAML_ALLOC(wosize, tag)`` is emitted *before* ``entry_ea`` (the first instruction that
    gives a register this block's pointer), so every pointer derived from ``r15`` is replaced at its
    definition (:class:`AllocDef`) and none can be read stale (N10); the call stays next to the
    stores of its block, as the exception view's constructor folding expects."""

    ea: int  # header store (key of the block)
    reg: str
    wosize: int
    tag: int
    entry_ea: int = 0


@dataclass(frozen=True, slots=True)
class AllocDef:
    """An instruction of an allocation sequence that makes ``reg`` point to the block whose header
    store is at ``block_ea``: it becomes ``reg = <that block's CAML_ALLOC result>``."""

    ea: int
    reg: str
    block_ea: int


@dataclass(frozen=True, slots=True)
class TryInfo:
    start_ea: int  # first instruction of the 4-instruction push sequence
    last_ea: int  # last instruction of it (the helper call is inserted after this one)
    handler: int


@dataclass(frozen=True, slots=True)
class RaiseInfo:
    start_ea: int
    last_ea: int  # the ``jmp r11``
    handler: int | None


@dataclass(frozen=True, slots=True)
class RewritePlan:
    """What the Hex-Rays pass does, as plain addresses (see ``hexrays_gc.py``).

    * ``delete``      -- machine instructions whose microcode is dropped (plumbing only).
    * ``to_goto``     -- conditional jumps that become unconditional (``ja ret; jmp gc`` polls).
    * ``allocs``      -- header stores dropped, one ``CAML_ALLOC`` call per block (at the entry of
      the allocation sequence); ``alloc_defs`` -- the instructions that give a register the
      pointer of a block (``lea rbx,[r15+8]``, ``add rax,24``...), replaced by a copy of it.
    * ``alloc_subs``  -- ``(call ea, bytes)``: ``call caml_allocN`` becomes ``r15 -= bytes``.
    * ``tries``       -- ``TRY_PUSH`` sites (-> ``CAML_TRY_BEGIN()`` + edge to the handler).
    * ``try_ends``    -- ``(first ea, last ea)`` of ``TRY_POP`` sites (-> ``CAML_TRY_END()``).
    * ``raises``      -- ``RAISE_NOTRACE`` sites (-> goto handler / ``CAML_RAISE_NOTRACE``).
    """

    delete: frozenset[int] = frozenset()
    to_goto: frozenset[int] = frozenset()
    allocs: tuple[AllocStore, ...] = ()
    alloc_defs: tuple[AllocDef, ...] = ()
    alloc_subs: tuple[tuple[int, int], ...] = ()
    tries: tuple[TryInfo, ...] = ()
    try_ends: tuple[tuple[int, int], ...] = ()
    raises: tuple[RaiseInfo, ...] = ()

    @property
    def handlers(self) -> frozenset[int]:
        return frozenset(t.handler for t in self.tries)

    def is_empty(self) -> bool:
        return not (
            self.delete or self.to_goto or self.allocs or self.alloc_subs or self.tries
            or self.try_ends or self.raises
        )  # fmt: skip


def _span(insns: Sequence[Insn], idx: dict[int, int], m: Match) -> list[Insn]:
    i = idx.get(m.start_ea)
    if i is None:
        return []
    out: list[Insn] = []
    while i < len(insns) and insns[i].ea < m.end_ea:
        out.append(insns[i])
        i += 1
    return out


def _regs_of(ins: Insn) -> set[str]:
    out: set[str] = set()
    for o in ins.operands:
        if o.kind is OpKind.REG:
            out.add(o.reg)
        elif o.kind is OpKind.MEM:
            out.update(r for r in (o.base, o.index) if r)
    return out


_PURE_WRITE = frozenset({"mov", "lea", "pop", "movzx", "movsx", "movsxd", "movabs"})


def _reads_of(ins: Insn) -> set[str]:
    """Registers an instruction reads (address registers, sources, read-modify-write dest)."""
    out: set[str] = set()
    for k, o in enumerate(ins.operands):
        if o.kind is OpKind.MEM:
            out.update(r for r in (o.base, o.index) if r)
        elif o.kind is OpKind.REG and (k > 0 or ins.mnem not in _PURE_WRITE):
            out.add(o.reg)
    return out


@dataclass(frozen=True, slots=True)
class AllocRegion:
    """The rewrite of one allocation sequence (see :func:`alloc_region`)."""

    entry_ea: int
    defs: tuple[AllocDef, ...]  # replaced by ``reg = <block pointer>``
    used: frozenset[int]  # indexes into ``defs`` of the ones whose value is read (or lives on)
    dead: frozenset[int]  # r15-derived instructions that only feed other (replaced) ones


def alloc_region(insns: Sequence[Insn], idx: dict[int, int], m: Match) -> AllocRegion | None:
    """Rewrite plan of the allocation ``m``, or ``None`` when it cannot be done *completely*.

    ``sub r15, N`` carves the blocks top-down; the pointers reach registers through ``lea``/``add``/
    ``sub``/``mov`` chains from ``r15`` and are often spilled, passed or stored *before* the header
    store (``lea rbx,[r15+8]; mov [rsp+x], rbx; mov [rbx-8], hdr``), so naming the block at its
    header store (what the first version did) left ``(value)(young_ptr - 5)`` in the output (N10).
    Here the registers' offsets from the new ``r15`` are followed through the straight-line
    sequence up to the last header store: every instruction that makes a register equal to a block
    pointer becomes ``reg = CAML_ALLOC result`` of that block; derived values that are no block
    pointer must never be read (``None`` otherwise: the sequence is left as the machine wrote it).
    """
    blocks = m.params.get("blocks", ())
    if not blocks or not m.params.get("complete"):
        return None
    if m.kind is Kind.ALLOC_INLINE:
        first = idx[m.start_ea] + 3  # sub, cmp, jb
    else:
        call = next((j for j in range(idx[m.start_ea], len(insns)) if insns[j].is_call), None)
        if call is None:
            return None
        first = call + 1
    ptr_of = {b.offset + abi.HEADER_SIZE: b for b in blocks}
    hdr = {b.header_ea: b for b in blocks}
    last_hdr = max(hdr)
    r15 = abi.ALLOC_PTR_REG
    off: dict[str, int] = {r15: 0}
    defs: list[AllocDef] = []
    dead: set[int] = set()
    cur: dict[str, int] = {}  # reg -> index in ``defs`` of the definition it holds
    used: set[int] = set()
    for i in range(first, len(insns)):
        ins = insns[i]
        if ins.ea > last_hdr:
            break
        if ins.is_branch:
            return None
        if ins.ea in hdr:
            o0 = ins.op(0)
            if o0 is None or off.get(o0.base) != hdr[ins.ea].offset + abi.HEADER_SIZE:
                return None
            if o0.base in cur:
                used.add(cur[o0.base])
            continue
        o0, o1 = ins.op(0), ins.op(1)
        dst = o0.reg if o0 is not None and o0.kind is OpKind.REG else ""
        new: int | None = None
        if dst and dst != r15:
            if ins.mnem == "lea" and o1 is not None and o1.kind is OpKind.MEM and (
                o1.base in off and not o1.index
            ):
                new = off[o1.base] + o1.disp
            elif ins.mnem in ("add", "sub") and dst in off and o1 is not None and o1.kind is OpKind.IMM:
                new = off[dst] + (o1.imm if ins.mnem == "add" else -o1.imm)
            elif ins.mnem == "mov" and o1 is not None and o1.kind is OpKind.REG and o1.reg in off:
                new = off[o1.reg]
        if new is not None:
            off[dst] = new
            if new in ptr_of:
                cur[dst] = len(defs)
                defs.append(AllocDef(ins.ea, dst, ptr_of[new].header_ea))
            else:
                cur.pop(dst, None)
                dead.add(ins.ea)  # an intermediate: must be overwritten before any read
            continue
        for r in _reads_of(ins):
            if r in off and (r == r15 or off[r] not in ptr_of):
                return None  # a half-derived pointer (or the young pointer) is used
            if r in cur:
                used.add(cur[r])
        if dst and ins.mnem not in _NO_DEF_MNEMS:
            if dst == r15:
                return None
            off.pop(dst, None)
            cur.pop(dst, None)
    used.update(cur.values())  # still held when the sequence ends
    if any(off[r] not in ptr_of for r in off if r != r15):
        return None  # a derived non-block pointer is still live when the sequence ends
    return AllocRegion(insns[first].ea, tuple(defs), frozenset(used), frozenset(dead))


def make_plan(
    insns: Sequence[Insn], matches: Sequence[Match], blocks: Sequence[Block] | None = None
) -> RewritePlan:
    """Derive the :class:`RewritePlan` of one function from its pattern matches."""
    by_ea = {i.ea: i for i in insns}
    idx = {i.ea: n for n, i in enumerate(insns)}
    blocks = blocks if blocks is not None else blocks_from_insns(
        insns, [m.params["handler"] for m in matches if m.kind is Kind.TRY_PUSH]
    )
    delete: set[int] = set()
    to_goto: set[int] = set()
    allocs: list[AllocStore] = []
    alloc_defs: list[AllocDef] = []
    regions: dict[int, AllocRegion | None] = {}
    subs: list[tuple[int, int]] = []
    tries: list[TryInfo] = []
    try_ends: list[tuple[int, int]] = []
    targets = raise_targets(insns, matches, blocks)
    raises: list[RaiseInfo] = []
    for m in matches:
        sp = _span(insns, idx, m)
        k = m.kind
        if k is Kind.ALLOC_INLINE:
            delete.update(i.ea for i in sp if i.mnem in ("cmp", "jb"))  # keep ``sub r15, N``
        elif k is Kind.ALLOC_CALL:
            call = next((i for i in sp if i.is_call), None)
            if call is not None:
                delete.add(call.ea)
                if m.params.get("callee") != "caml_allocN" and m.params.get("bytes"):
                    subs.append((call.ea, m.params["bytes"]))
        elif k is Kind.POLL:
            delete.update(i.ea for i in sp)
            if m.params["jcc"] == "ja":
                ja = next(i for i in sp if i.mnem == "ja")
                delete.discard(ja.ea)
                to_goto.add(ja.ea)
        elif k is Kind.STACK_CHECK:
            delete.update(i.ea for i in sp)
        elif k is Kind.TRY_PUSH and sp:
            delete.update(i.ea for i in sp)
            tries.append(TryInfo(sp[0].ea, sp[-1].ea, m.params["handler"]))
        elif k is Kind.TRY_POP and sp:
            delete.update(i.ea for i in sp)
            try_ends.append((sp[0].ea, sp[-1].ea))
        elif k is Kind.RAISE_NOTRACE and sp:
            delete.update(i.ea for i in sp)
            raises.append(RaiseInfo(sp[0].ea, sp[-1].ea, targets.get(m.start_ea)))
        if k in (Kind.ALLOC_INLINE, Kind.ALLOC_CALL):
            region = alloc_region(insns, idx, m)
            regions[m.start_ea] = region
            if region is None:
                continue
            for blk in m.params.get("blocks", ()):
                st = by_ea.get(blk.header_ea)
                o0 = st.op(0) if st is not None else None
                if st is None or o0 is None or o0.kind is not OpKind.MEM or not o0.base:
                    continue
                delete.add(blk.header_ea)
                mine = [k for k, d in enumerate(region.defs) if d.block_ea == blk.header_ea]
                live = [region.defs[k].ea for k in mine if k in region.used]
                first_def = min(live or [region.defs[k].ea for k in mine], default=region.entry_ea)
                allocs.append(AllocStore(blk.header_ea, o0.base, blk.wosize, blk.tag, first_def))
            alloc_defs.extend(region.defs)
            delete.update(d.ea for d in region.defs)
            delete.update(region.dead)
    # r15 (the young pointer) is plumbing too: drop the ``sub r15, N`` of allocations whose blocks
    # all come from CAML_ALLOC *and* when no other instruction of the function reads r15.
    r15 = abi.ALLOC_PTR_REG
    allocs_m = [m for m in matches if m.kind in (Kind.ALLOC_INLINE, Kind.ALLOC_CALL)]
    if allocs_m and all(m.kind is Kind.ALLOC_INLINE for m in allocs_m) and all(
        regions.get(m.start_ea) is not None for m in allocs_m
    ):
        covered = set(delete)
        for m in allocs_m:
            covered.add(m.start_ea)
            j = idx[m.start_ea] + 1
            while j < len(insns) and insns[j].ea < m.end_ea:
                if r15 in _regs_of(insns[j]):
                    covered.add(insns[j].ea)
                j += 1
        if all(i.ea in covered for i in insns if r15 in _regs_of(i)):
            delete.update(m.start_ea for m in allocs_m)
    # never delete a ``to_goto`` insn, nor anything twice-claimed as both
    delete -= to_goto
    return RewritePlan(
        delete=frozenset(delete),
        to_goto=frozenset(to_goto),
        allocs=tuple(sorted(allocs, key=lambda a: a.ea)),
        alloc_defs=tuple(sorted(alloc_defs, key=lambda d: (d.ea, d.reg))),
        alloc_subs=tuple(sorted(subs)),
        tries=tuple(sorted(tries, key=lambda t: t.start_ea)),
        try_ends=tuple(sorted(try_ends)),
        raises=tuple(sorted(raises, key=lambda r: r.start_ea)),
    )


def describe_plan(p: RewritePlan) -> str:
    """One-line summary used in logs and tests."""
    return (
        f"delete {len(p.delete)} insns, {len(p.allocs)} CAML_ALLOC, {len(p.tries)} try, "
        f"{len(p.try_ends)} try-end, {len(p.raises)} raise_notrace"
    )
