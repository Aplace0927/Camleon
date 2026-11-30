"""Frametable (GC root map) parser. Pure: bytes in, dataclasses out (WP4.5).

Ref (OCaml 5.4): runtime/caml/frame_descriptors.h (descriptor layout and flag bits),
runtime/frame_descriptors.c ``next_frame_descr``, asmcomp/emitaux.ml ``emit_frames`` (writer),
asmcomp/amd64/emit.mlp ``record_frame_label`` (live offsets), runtime/backtrace_nat.c
``caml_debuginfo_location`` (debuginfo bit packing). ABI doc section 9 (WP4.5 subsection).

Layout of ``camlX.frametable`` (descriptors back to back, each 8-aligned)::

    word  num_descriptors
    word  retaddr                       absolute address of the instruction after the call
    u16   frame_data                    frame size | flags (bit0 debuginfo, bit1 allocs); 0xFFFF = return-to-C
    u16   num_live
    u16   live_ofs[num_live]            even: rsp offset of a stack slot; odd: (reg index << 1) | 1
    [alloc]  u8 num_allocs; u8 len_minus_1[num_allocs]          (wosize - 1)
    [debug]  align 4; i32 rel_ofs[alloc ? num_allocs : 1]       (relative to the i32 itself; 0 = none)

The only per-version difference (5.0.0 .. 5.5.2) is the bit packing of the two debuginfo words
(``legacy`` for < 5.2, ``packed`` from 5.2; see :func:`debuginfo_is_legacy`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum

from src.core import abi
from src.core.errors import CamleonAnalysisError
from src.core.memory import MemoryReader

# Bound on a table: the count word is untrusted (a frametable of the biggest real unit has a few
# 10^4 descriptors). Also bounds the work spent on garbage.
MAX_DESCRIPTORS = 1 << 20
# Bounds on one descriptor (u16 num_live, u8 num_allocs) and on inlining chains / name lengths.
MAX_LIVE = 0xFFFF
MAX_INLINE_DEPTH = 64
MAX_NAME_LEN = 4096


class FrametableError(CamleonAnalysisError):
    """Malformed frametable data (bad count, truncated descriptor, bad debuginfo pointer)."""


class RootKind(Enum):
    STACK = "stack"  # value at ``rsp + offset`` of the frame
    REG = "reg"  # value in a hard register (saved in ``Caml_state->gc_regs`` during GC)


@dataclass(frozen=True, slots=True)
class Root:
    """One live GC root. ``offset``: byte offset from rsp (stack) or register index (reg)."""

    kind: RootKind
    offset: int
    reg_name: str | None = None

    def __str__(self) -> str:
        if self.kind is RootKind.STACK:
            return f"[rsp+{self.offset}]"
        return self.reg_name or f"reg{self.offset}"


@dataclass(frozen=True, slots=True)
class DebugInfo:
    """One source location (one level of an inlining chain, innermost first)."""

    file: str
    line: int
    end_line: int
    start_char: int  # relative to the start of ``line``
    end_char: int  # relative to the start of ``line`` (``loc_end_offset``), as Printexc shows it
    defname: str | None  # e.g. ``S02_closures.make_adder2.(fun)``
    is_raise: bool = False

    def format(self, base_name: bool = True) -> str:
        f = self.file.replace("\\", "/").rsplit("/", 1)[-1] if base_name else self.file
        return f"{f}:{self.line}:{self.start_char}-{self.end_char}"


@dataclass(frozen=True, slots=True)
class FrameDescr:
    """One frame descriptor: what the GC (and the backtrace code) knows about a return address."""

    retaddr: int
    frame_size: int  # bytes, without the return address; 0 for return-to-C
    live: tuple[Root, ...]
    flags: int  # raw low two bits of frame_data (bit0 debuginfo, bit1 allocs)
    alloc_lengths: tuple[int, ...] | None  # wosize (fields, header excluded) per allocation
    # Source location chain (innermost first). For alloc frames: the first allocation's.
    debuginfo: tuple[DebugInfo, ...] | None = None
    # Alloc frames only: per allocation, its chain (``None`` = no location recorded).
    alloc_debuginfo: tuple[tuple[DebugInfo, ...] | None, ...] | None = None
    return_to_c: bool = False
    ea: int = 0  # address of the descriptor itself
    size: int = 0  # bytes occupied by the descriptor (aligned)

    @property
    def has_debug(self) -> bool:
        return bool(self.flags & abi.FRAME_FLAG_DEBUG)

    @property
    def is_alloc(self) -> bool:
        return self.alloc_lengths is not None

    @property
    def alloc_total_words(self) -> int | None:
        """Words taken from the minor heap by this GC point: sum of (wosize + header)."""
        if self.alloc_lengths is None:
            return None
        return sum(n + 1 for n in self.alloc_lengths)

    @property
    def stack_roots(self) -> tuple[Root, ...]:
        return tuple(r for r in self.live if r.kind is RootKind.STACK)

    @property
    def reg_roots(self) -> tuple[Root, ...]:
        return tuple(r for r in self.live if r.kind is RootKind.REG)

    @property
    def location(self) -> DebugInfo | None:
        """Innermost source location, if any."""
        return self.debuginfo[0] if self.debuginfo else None


@dataclass(slots=True)
class FrametableParse:
    """Result of :func:`parse_frametable_ex`: descriptors plus every problem met on the way."""

    table_ea: int
    declared: int  # num_descriptors word (0 if unreadable)
    descrs: list[FrameDescr] = field(default_factory=list)
    errors: list[FrametableError] = field(default_factory=list)
    end_ea: int = 0  # address after the last parsed descriptor
    legacy_debuginfo: bool = False  # format actually used for the debuginfo words

    @property
    def ok(self) -> bool:
        return not self.errors and len(self.descrs) == self.declared


# --------------------------------------------------------------------------- format selection


def debuginfo_is_legacy(profile: abi.Profile | None) -> bool:
    """True for the OCaml 5.0/5.1 debuginfo packing (see :func:`abi.frame_debuginfo_legacy`)."""
    return abi.frame_debuginfo_legacy(profile or abi.DEFAULT_PROFILE)


def reg_name(index: int) -> str:
    """Name of hard register ``index`` in the live-offset encoding (asmcomp/amd64/proc.ml)."""
    if 0 <= index < len(abi.INT_ALLOC_REGS):
        return abi.INT_ALLOC_REGS[index]
    return f"reg{index}"


# --------------------------------------------------------------------------- low-level reads


def _u16(reader: MemoryReader, ea: int) -> int:
    return int.from_bytes(reader.bytes(ea, 2), "little")


def _u32(reader: MemoryReader, ea: int) -> int:
    return int.from_bytes(reader.bytes(ea, 4), "little")


def _s32(reader: MemoryReader, ea: int) -> int:
    return int.from_bytes(reader.bytes(ea, 4), "little", signed=True)


def _align(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def _cstring(reader: MemoryReader, ea: int) -> str:
    """NUL-terminated string at ``ea`` (bounded; undecodable bytes replaced)."""
    out = bytearray()
    while len(out) < MAX_NAME_LEN:
        try:
            chunk = reader.bytes(ea + len(out), 32)
        except CamleonAnalysisError:
            # near the end of a mapped region: fall back to single bytes
            try:
                chunk = reader.bytes(ea + len(out), 1)
            except CamleonAnalysisError as exc:
                raise FrametableError(ea + len(out), "unterminated string") from exc
        i = chunk.find(b"\0")
        if i >= 0:
            out += chunk[:i]
            return out.decode("utf-8", "replace")
        out += chunk
    raise FrametableError(ea, "string too long")


# --------------------------------------------------------------------------- debuginfo


def decode_debuginfo_chain(
    reader: MemoryReader,
    dbg: int,
    legacy: bool = False,
    strings: dict[int, str] | None = None,
) -> tuple[DebugInfo, ...]:
    """Decode the debuginfo (inlining chain, innermost first) starting at ``dbg``.

    Ref: backtrace_nat.c ``caml_debuginfo_location`` / ``caml_debuginfo_next``. Raises
    :class:`FrametableError` on unreadable data.
    """
    out: list[DebugInfo] = []
    p = dbg
    strings = {} if strings is None else strings  # file/defname strings are shared by many chains

    def text(ea: int) -> str:
        if ea not in strings:
            strings[ea] = _cstring(reader, ea)
        return strings[ea]

    try:
        for _ in range(MAX_INLINE_DEPTH):
            info1 = _u32(reader, p)
            info2 = _u32(reader, p + 4)
            name_info = p + (info1 & 0x3FFFFFC)
            file_ea = name_info + _s32(reader, name_info)
            if legacy:
                # llllllllllllllllllll aaaaaaaa bbbbbbbbbb f(24) k n   (info2:info1)
                line = end_line = info2 >> 12
                start = (info2 >> 4) & 0xFF
                end = ((info2 & 0xF) << 6) | (info1 >> 26)
                name_ea = name_info + 4
            elif info2 & 0x80000000:
                # partially packed: name_and_loc_info {i32 file_offs; u16 start; u16 end; i32 end_off}
                line = (info2 >> 12) & 0x7FFFF
                end_line = line + (((info2 & 0xFFF) << 6) | (info1 >> 26))
                start = _u16(reader, name_info + 4)
                end = _u32(reader, name_info + 8)  # end_offset (i32, never negative in practice)
                name_ea = name_info + 12
            else:
                # fully packed: l(12) m(3) a(6) b(7) o(9) f(24) k n
                line = info2 >> 19
                end_line = line + ((info2 >> 16) & 0x7)
                start = (info2 >> 10) & 0x3F
                end = ((info2 >> 3) & 0x7F) + (((info2 & 0x7) << 6) | (info1 >> 26))
                name_ea = name_info + 4
            out.append(
                DebugInfo(
                    file=text(file_ea),
                    line=line,
                    end_line=end_line,
                    start_char=start,
                    end_char=end,
                    defname=text(name_ea) or None,
                    is_raise=bool(info1 & 2),
                )
            )
            if not info1 & 1:
                return tuple(out)
            p += 8
    except CamleonAnalysisError as exc:
        raise FrametableError(dbg, f"bad debuginfo: {exc.reason}") from exc
    raise FrametableError(dbg, "debuginfo chain too long")


# --------------------------------------------------------------------------- descriptors


@dataclass(slots=True)
class _Raw:
    """Structure of one descriptor with the debuginfo still as addresses."""

    ea: int
    retaddr: int
    frame_data: int
    live: tuple[Root, ...]
    allocs: tuple[int, ...] | None
    dbg: tuple[int, ...]  # absolute debuginfo addresses; 0 = none
    end: int


def _read_raw(reader: MemoryReader, ea: int) -> _Raw:
    ws = reader.word_size
    retaddr = reader.word(ea)
    p = ea + ws
    frame_data = _u16(reader, p)
    num_live = _u16(reader, p + 2)
    p += 4
    if retaddr < 4096:  # runtime/frame_descriptors.c: CAMLassert(d->retaddr >= 4096)
        raise FrametableError(ea, f"implausible return address 0x{retaddr:X}")
    if frame_data == abi.FRAME_RETURN_TO_C:
        if num_live != 0:
            raise FrametableError(ea, "return-to-C descriptor with live roots")
        return _Raw(ea, retaddr, frame_data, (), None, (), _align(p, ws))
    live_raw = reader.bytes(p, 2 * num_live) if num_live else b""
    live: list[Root] = []
    for i in range(num_live):
        ofs = int.from_bytes(live_raw[2 * i : 2 * i + 2], "little")
        if ofs & 1:
            idx = ofs >> 1
            live.append(Root(RootKind.REG, idx, reg_name(idx)))
        else:
            live.append(Root(RootKind.STACK, ofs))
    p += 2 * num_live
    allocs: tuple[int, ...] | None = None
    n_alloc = 0
    if frame_data & abi.FRAME_FLAG_ALLOC:
        n_alloc = reader.byte(p)
        allocs = tuple(b + 1 for b in reader.bytes(p + 1, n_alloc))  # wosize = stored + 1
        p += 1 + n_alloc
    dbg: tuple[int, ...] = ()
    if frame_data & abi.FRAME_FLAG_DEBUG:
        p = _align(p, 4)
        cnt = n_alloc if allocs is not None else 1
        dbg = tuple(
            (p + 4 * i + _s32(reader, p + 4 * i)) if _s32(reader, p + 4 * i) else 0
            for i in range(cnt)
        )
        p += 4 * cnt
    return _Raw(ea, retaddr, frame_data, tuple(live), allocs, dbg, _align(p, ws))


def _build(
    reader: MemoryReader,
    raw: _Raw,
    legacy: bool,
    errors: list[FrametableError],
    decode: bool = True,
    memo: tuple[dict[int, tuple[DebugInfo, ...] | None], dict[int, str]] | None = None,
) -> FrameDescr:
    flags = 0 if raw.frame_data == abi.FRAME_RETURN_TO_C else raw.frame_data & abi.FRAME_FLAG_MASK
    chains: list[tuple[DebugInfo, ...] | None] = []
    for d in raw.dbg if decode else ():
        if not d:
            chains.append(None)
            continue
        chains_memo, strings = memo if memo is not None else ({}, {})
        if d in chains_memo:  # identical locations are emitted once and shared
            chains.append(chains_memo[d])
            continue
        try:
            chains_memo[d] = decode_debuginfo_chain(reader, d, legacy, strings)
        except FrametableError as exc:
            errors.append(exc)
            chains_memo[d] = None
        chains.append(chains_memo[d])
    debuginfo = None
    alloc_dbg = None
    if raw.allocs is not None:
        if chains:
            alloc_dbg = tuple(chains)
            debuginfo = next((c for c in chains if c), None)
    elif chains:
        debuginfo = chains[0]
    return FrameDescr(
        retaddr=raw.retaddr,
        frame_size=0 if raw.frame_data == abi.FRAME_RETURN_TO_C else raw.frame_data & ~abi.FRAME_FLAG_MASK,
        live=raw.live,
        flags=flags,
        alloc_lengths=raw.allocs,
        debuginfo=debuginfo,
        alloc_debuginfo=alloc_dbg,
        return_to_c=raw.frame_data == abi.FRAME_RETURN_TO_C,
        ea=raw.ea,
        size=raw.end - raw.ea,
    )


# Distinct locations needed before the packing guess is trusted, and the "is legacy" threshold.
_GUESS_MIN_SAMPLES = 8
_GUESS_STOP_AT = 64


def _legacy_votes(reader: MemoryReader, raws: Iterable[_Raw], seen: set[int]) -> tuple[int, int]:
    """``(locations whose info1 >> 26 is non-zero, locations)`` over new distinct debuginfos."""
    nonzero = total = 0
    for r in raws:
        for d in r.dbg[:1]:
            if not d or d in seen:
                continue
            seen.add(d)
            try:
                info1 = _u32(reader, d)
            except CamleonAnalysisError:
                continue
            total += 1
            nonzero += (info1 >> 26) != 0
        if len(seen) >= _GUESS_STOP_AT:
            break
    return nonzero, total


def _verdict(nonzero: int, total: int) -> bool | None:
    return None if total < _GUESS_MIN_SAMPLES else nonzero * 2 > total


def _guess_legacy(reader: MemoryReader, raws: Sequence[_Raw]) -> bool | None:
    """Detect the 5.0/5.1 debuginfo packing from the data (5.1 and 5.2 share a symbol scheme).

    ``info1 >> 26`` holds the low 6 bits of the *end column* in the legacy packing (non-zero for
    ~99% of locations) but the low 6 bits of ``end_bol - start_bol`` in the 5.2+ packing (zero for
    every single-line location, i.e. ~93% of them): measured on all samples 5.0.0 .. 5.5.2
    (every unit: 0.98..1.0 legacy vs 0.0..0.11 packed). ``None`` if there are too few locations.
    """
    return _verdict(*_legacy_votes(reader, raws, set()))


def guess_legacy_debuginfo(
    reader: MemoryReader, table_eas: Iterable[int], max_descriptors: int = MAX_DESCRIPTORS
) -> bool | None:
    """:func:`_guess_legacy` aggregated over several tables (stops once enough locations)."""
    seen: set[int] = set()
    nonzero = total = 0
    for ea in table_eas:
        try:
            declared = min(reader.word(ea), max_descriptors)
        except CamleonAnalysisError:
            continue
        p = ea + reader.word_size
        raws: list[_Raw] = []
        for _ in range(declared):
            try:
                raw = _read_raw(reader, p)
            except CamleonAnalysisError:
                break
            raws.append(raw)
            p = raw.end
            if len(raws) >= 4096:
                break
        nz, t = _legacy_votes(reader, raws, seen)
        nonzero += nz
        total += t
        if total >= _GUESS_STOP_AT:
            break
    return _verdict(nonzero, total)


def parse_frametable_ex(
    reader: MemoryReader,
    ea: int,
    profile: abi.Profile | None = None,
    *,
    debuginfo: str = "auto",
    max_descriptors: int = MAX_DESCRIPTORS,
    decode_debuginfo: bool = True,
) -> FrametableParse:
    """Parse the frametable at ``ea``; never raises (problems land in ``result.errors``).

    ``debuginfo``: ``"profile"`` (use ``profile``), ``"legacy"``, ``"packed"``, or ``"auto"``
    (profile; a 5.2+ profile is overridden when the data has the 5.0/5.1 packing, see
    :func:`_guess_legacy`). Pass ``legacy`` explicitly (``"legacy"``/``"packed"``) to skip it.
    Stops at the first structurally broken descriptor (the rest cannot be located).
    """
    res = FrametableParse(table_ea=ea, declared=0)
    try:
        declared = reader.word(ea)
    except CamleonAnalysisError as exc:
        res.errors.append(FrametableError(ea, f"cannot read descriptor count: {exc.reason}"))
        return res
    res.declared = declared
    res.end_ea = ea + reader.word_size
    if declared > max_descriptors:
        res.errors.append(FrametableError(ea, f"descriptor count {declared} exceeds the bound"))
        res.declared = 0
        return res
    raws: list[_Raw] = []
    p = ea + reader.word_size
    for i in range(declared):
        try:
            raw = _read_raw(reader, p)
        except CamleonAnalysisError as exc:
            reason = exc.reason if isinstance(exc, FrametableError) else f"unreadable: {exc.reason}"
            res.errors.append(FrametableError(p, f"descriptor {i}/{declared}: {reason}"))
            break
        raws.append(raw)
        p = raw.end
    res.end_ea = p
    if debuginfo == "legacy":
        legacy = True
    elif debuginfo == "packed":
        legacy = False
    else:
        legacy = debuginfo_is_legacy(profile)
        if debuginfo == "auto" and decode_debuginfo and not legacy:
            guess = _guess_legacy(reader, raws)  # profile said 5.2+ but the words say 5.0/5.1
            legacy = bool(guess)
    res.legacy_debuginfo = legacy
    memo: tuple[dict[int, tuple[DebugInfo, ...] | None], dict[int, str]] = ({}, {})
    for raw in raws:
        res.descrs.append(_build(reader, raw, legacy, res.errors, decode_debuginfo, memo))
    return res


def parse_frametable(
    reader: MemoryReader,
    ea: int,
    profile: abi.Profile | None = None,
    **kwargs: object,
) -> list[FrameDescr]:
    """Strict variant of :func:`parse_frametable_ex`: raises the first :class:`FrametableError`."""
    res = parse_frametable_ex(reader, ea, profile, **kwargs)  # type: ignore[arg-type]
    if res.errors:
        raise res.errors[0]
    return res.descrs


# --------------------------------------------------------------------------- queries


class FrameIndex:
    """``retaddr -> FrameDescr`` over any number of tables, sorted for range queries."""

    def __init__(self, descrs: Iterable[FrameDescr] = ()) -> None:
        self._by_ret: dict[int, FrameDescr] = {}
        self._sorted: list[int] | None = None
        for d in descrs:
            self.add(d)

    def add(self, d: FrameDescr) -> None:
        self._by_ret[d.retaddr] = d
        self._sorted = None

    def __len__(self) -> int:
        return len(self._by_ret)

    def get(self, retaddr: int) -> FrameDescr | None:
        return self._by_ret.get(retaddr)

    def __contains__(self, retaddr: int) -> bool:
        return retaddr in self._by_ret

    def retaddrs(self) -> list[int]:
        if self._sorted is None:
            self._sorted = sorted(self._by_ret)
        return self._sorted

    def in_range(self, lo: int, hi: int) -> list[FrameDescr]:
        """Descriptors with ``lo < retaddr <= hi`` (call sites of the function ``[lo, hi)``)."""
        import bisect

        r = self.retaddrs()
        i = bisect.bisect_right(r, lo)
        j = bisect.bisect_right(r, hi)
        return [self._by_ret[a] for a in r[i:j]]


@dataclass(frozen=True, slots=True)
class FunctionSlots:
    """What the frametable says about the stack frame of one function (WP2.6 input)."""

    frame_sizes: tuple[int, ...]  # distinct frame sizes of its call sites
    value_slots: dict[int, int]  # rsp offset -> number of call sites where it holds a ``value``
    call_sites: int


def function_value_slots(descrs: Iterable[FrameDescr]) -> FunctionSlots:
    """Stack slots that hold a ``value`` at some GC point of one function.

    Offsets are relative to rsp *at the call site* (frame size included), so they are
    comparable within a function except across the prologue/epilogue where rsp moves
    (``frame_size`` differs); callers can group by ``frame_size`` first.
    """
    sizes: set[int] = set()
    slots: dict[int, int] = {}
    n = 0
    for d in descrs:
        if d.return_to_c:
            continue
        n += 1
        sizes.add(d.frame_size)
        for r in d.live:
            if r.kind is RootKind.STACK:
                slots[r.offset] = slots.get(r.offset, 0) + 1
    return FunctionSlots(tuple(sorted(sizes)), dict(sorted(slots.items())), n)


def describe(d: FrameDescr) -> str:
    """One-line text: ``frame 24, live [rsp+8], rbx; alloc 3 words · f.ml:12:4-17``."""
    parts = [f"frame {d.frame_size}"]
    if d.return_to_c:
        return "return to C (runtime stack boundary)"
    parts.append("live " + (", ".join(str(r) for r in d.live) if d.live else "-"))
    text = ", ".join(parts)
    if d.alloc_lengths is not None:
        text += (
            "; alloc " + "+".join(str(n) for n in d.alloc_lengths) + " words"
            if d.alloc_lengths
            else "; poll"  # alloc frame without allocations = Ipoll GC point
        )
    chain = d.debuginfo or ()
    if chain:
        text += f" \u00b7 {chain[0].format()}"
        if len(chain) > 1:
            text += f" (inlined into {chain[-1].format()})"
    return text
