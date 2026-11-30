"""OCaml object model: classify the block at an address into a typed union (pure, no IDA).

Ref: ABI doc section 3 (header, tags) and 4 (closures); runtime/caml/mlvalues.h.

Addressing: like ``src.core.scan.Candidate.ea`` and ``closure.decode_closure``, ``ea`` is the
**value address** (first field); the header word sits at ``ea - word_size``.

* :func:`analyze_object` decodes and raises :class:`CamleonAnalysisError` on malformed data
  (contract C3/C8).
* :func:`classify` is the forgiving wrapper: ``None`` instead of raising.

Tag dispatch goes through :data:`HANDLERS` (``dict[int, handler]``, ``abi.Tag`` is an ``IntEnum``
so enum members and ints are interchangeable keys). Tags 0..243 have no entry of their own:
:func:`handler_for` falls back to :func:`_decode_block`. Register new kinds with
:func:`register`.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

from src.core import abi
from src.core.closure import ClosureBlock, ClosureFn, decode_closure
from src.core.errors import CamleonAnalysisError, NotAnObject
from src.core.header import Header, decode_header
from src.core.memory import MemoryReader, signed

DEFAULT_MAX_WOSIZE = 1 << 20
_PTR_MIN = 0x1000
_PTR_MAX = 1 << 47

# ---------------------------------------------------------------------------
# Field helpers
# ---------------------------------------------------------------------------


class FieldKind(Enum):
    INT = "int"  # tagged immediate (bit 0 set)
    NULL = "null"  # 0 (uninitialised / not yet filled in at startup)
    POINTER = "pointer"  # word-aligned plausible address
    OTHER = "other"


def is_tagged_int(word: int) -> bool:
    """mlvalues.h Is_long."""
    return bool(word & 1)


def untag(word: int, word_size: int = abi.WORD_SIZE) -> int:
    """Signed OCaml int of a tagged word. Ref: mlvalues.h Long_val."""
    return signed(word, 8 * word_size) >> 1


def field_kind(
    word: int,
    pointer_ranges: Sequence[tuple[int, int]] | None = None,
    word_size: int = abi.WORD_SIZE,
) -> FieldKind:
    """Classify a scannable field. Pointers must lie in ``pointer_ranges`` when given."""
    if word & 1:
        return FieldKind.INT
    if word == 0:
        return FieldKind.NULL
    if word & (word_size - 1):
        return FieldKind.OTHER
    if pointer_ranges is not None:
        if any(lo <= word < hi for lo, hi in pointer_ranges):
            return FieldKind.POINTER
        return FieldKind.OTHER
    return FieldKind.POINTER if _PTR_MIN <= word < _PTR_MAX else FieldKind.OTHER


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BlockModel:
    """Decoded model of one OCaml heap/static block: value address and header (base class)."""

    ea: int
    header: Header

    @property
    def tag(self) -> int:
        return self.header.tag

    @property
    def wosize(self) -> int:
        return self.header.wosize

    @property
    def header_ea(self) -> int:
        return self.ea - abi.WORD_SIZE

    @property
    def end(self) -> int:
        return self.ea + self.header.wosize * abi.WORD_SIZE


@dataclass(frozen=True, slots=True)
class Block(BlockModel):
    """Structured block, tags 0..243 (tuple, record, constructor, array, module block, list cell)
    and tag 245 (continuation, treated as an opaque scannable block)."""

    fields: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Closure(BlockModel):
    """Closure block: functions (infix chain) then environment."""

    block: ClosureBlock

    @property
    def funcs(self) -> tuple[ClosureFn, ...]:
        return self.block.funcs

    @property
    def env_start(self) -> int:
        return self.block.env_start_words

    @property
    def env(self) -> tuple[int, ...]:
        return self.block.env


@dataclass(frozen=True, slots=True)
class String(BlockModel):
    """String/bytes block; ``data`` excludes padding. Ref: runtime/str.c caml_string_length."""

    length: int
    data: bytes
    well_padded: bool

    @property
    def text(self) -> str:
        return self.data.decode("utf-8", errors="replace")


@dataclass(frozen=True, slots=True)
class Double(BlockModel):
    value: float


@dataclass(frozen=True, slots=True)
class DoubleArray(BlockModel):
    """Float array / all-float record."""

    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Custom(BlockModel):
    """``[ops*; payload...]``. ``ops_name`` is the symbol at ``ops_ea`` (``""`` if unnamed)."""

    ops_ea: int
    ops_name: str
    payload: tuple[int, ...]

    @property
    def kind(self) -> str:
        """``int32``/``int64``/``nativeint``/``bigarray`` for the standard ops, else the name."""
        name = self.ops_name
        for key, kind in _CUSTOM_KINDS:
            if key in name:
                return kind
        return name

    @property
    def int_value(self) -> int | None:
        """Decoded payload for boxed ints (signed), else ``None``."""
        if not self.payload:
            return None
        if self.kind == "int32":
            return signed(self.payload[0], 32)
        if self.kind in ("int64", "nativeint"):
            return signed(self.payload[0], 64)
        return None


# name fragments of the runtime's custom_operations symbols (runtime/{ints,bigarray}.c)
_CUSTOM_KINDS = (
    ("int32_ops", "int32"),
    ("int64_ops", "int64"),
    ("nativeint_ops", "nativeint"),
    ("ba_ops", "bigarray"),
)


@dataclass(frozen=True, slots=True)
class Lazy(BlockModel):
    """Lazy_tag (unevaluated, ``field`` = thunk closure) or Forcing_tag (being forced)."""

    field: int
    forcing: bool = False


@dataclass(frozen=True, slots=True)
class Forward(BlockModel):
    """Forward_tag: forced lazy, ``target`` is the value."""

    target: int


@dataclass(frozen=True, slots=True)
class Infix(BlockModel):
    """Infix header inside a closure: ``offset`` words back to the closure's start."""

    offset: int

    @property
    def closure_ea(self) -> int:
        return self.ea - self.offset * abi.WORD_SIZE


@dataclass(frozen=True, slots=True)
class ObjectBlock(BlockModel):
    """Object_tag: OO objects ``[methods; oid; ivars...]`` and exception constructors."""

    fields: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Abstract(BlockModel):
    """Abstract_tag (= No_scan_tag): raw bytes the GC never scans."""

    data: bytes


# ---------------------------------------------------------------------------
# Registry + handlers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Context:
    reader: MemoryReader
    profile: abi.Profile
    pointer_ranges: Sequence[tuple[int, int]] | None = None


Handler = Callable[[Context, int, Header], BlockModel]
HANDLERS: dict[int, Handler] = {}


def register(*tags: int) -> Callable[[Handler], Handler]:
    """Decorator: register ``handler`` for the given tags."""

    def deco(fn: Handler) -> Handler:
        for t in tags:
            HANDLERS[int(t)] = fn
        return fn

    return deco


def handler_for(tag: int) -> Handler | None:
    """Registered handler, else the structured-block handler for tags 0..243."""
    h = HANDLERS.get(tag)
    if h is not None:
        return h
    if 0 <= tag < abi.Tag.FORCING:
        return _decode_block
    return None


def _words(ctx: Context, ea: int, n: int) -> tuple[int, ...]:
    ws = ctx.reader.word_size
    if n == 0:
        return ()
    raw = ctx.reader.bytes(ea, n * ws)
    return struct.unpack(f"<{n}{'Q' if ws == 8 else 'I'}", raw)


def _decode_block(ctx: Context, ea: int, h: Header) -> BlockModel:
    return Block(ea, h, _words(ctx, ea, h.wosize))


@register(abi.Tag.CONT)
def _decode_cont(ctx: Context, ea: int, h: Header) -> BlockModel:
    return Block(ea, h, _words(ctx, ea, h.wosize))


@register(abi.Tag.CLOSURE)
def _decode_closure(ctx: Context, ea: int, h: Header) -> BlockModel:
    return Closure(ea, h, decode_closure(ctx.reader, ea))


@register(abi.Tag.STRING)
def _decode_string(ctx: Context, ea: int, h: Header) -> BlockModel:
    ws = ctx.reader.word_size
    if h.wosize < 1:
        raise CamleonAnalysisError(ea, "string with wosize 0")
    total = h.wosize * ws
    raw = ctx.reader.bytes(ea, total)
    last = raw[-1]
    if last >= ws:
        raise CamleonAnalysisError(ea, f"bad string padding byte {last}")
    length = total - 1 - last
    well_padded = not any(raw[length : total - 1])
    return String(ea, h, length, raw[:length], well_padded)


@register(abi.Tag.DOUBLE)
def _decode_double(ctx: Context, ea: int, h: Header) -> BlockModel:
    if h.wosize != 1:
        raise CamleonAnalysisError(ea, f"boxed float with wosize {h.wosize}")
    (v,) = struct.unpack("<d", ctx.reader.bytes(ea, 8))
    return Double(ea, h, v)


@register(abi.Tag.DOUBLE_ARRAY)
def _decode_double_array(ctx: Context, ea: int, h: Header) -> BlockModel:
    if h.wosize < 1:
        raise CamleonAnalysisError(ea, "empty double array")
    n = h.wosize * ctx.reader.word_size // 8
    vals = struct.unpack(f"<{n}d", ctx.reader.bytes(ea, n * 8))
    return DoubleArray(ea, h, vals)


@register(abi.Tag.CUSTOM)
def _decode_custom(ctx: Context, ea: int, h: Header) -> BlockModel:
    if h.wosize < 2:
        raise CamleonAnalysisError(ea, f"custom block with wosize {h.wosize}")
    ws = ctx.reader.word_size
    words = _words(ctx, ea, h.wosize)
    ops = words[0]
    if ops == 0:
        raise NotAnObject(ea, "custom block with a null ops pointer (not an object)")
    if ops & (ws - 1):
        raise CamleonAnalysisError(ea, f"custom ops pointer 0x{ops:X} not a pointer")
    return Custom(ea, h, ops, ctx.reader.name(ops), words[1:])


def _single_field(ctx: Context, ea: int, h: Header, what: str) -> int:
    if h.wosize != 1:
        raise CamleonAnalysisError(ea, f"{what} with wosize {h.wosize}")
    return ctx.reader.word(ea)


@register(abi.Tag.LAZY)
def _decode_lazy(ctx: Context, ea: int, h: Header) -> BlockModel:
    return Lazy(ea, h, _single_field(ctx, ea, h, "lazy"), False)


@register(abi.Tag.FORCING)
def _decode_forcing(ctx: Context, ea: int, h: Header) -> BlockModel:
    return Lazy(ea, h, _single_field(ctx, ea, h, "forcing lazy"), True)


@register(abi.Tag.FORWARD)
def _decode_forward(ctx: Context, ea: int, h: Header) -> BlockModel:
    return Forward(ea, h, _single_field(ctx, ea, h, "forward"))


@register(abi.Tag.INFIX)
def _decode_infix(ctx: Context, ea: int, h: Header) -> BlockModel:
    # wosize = offset in words from the enclosing closure's start (ABI doc section 3)
    if h.wosize < 1:
        raise CamleonAnalysisError(ea, "infix header with offset 0")
    return Infix(ea, h, h.wosize)


@register(abi.Tag.OBJECT)
def _decode_object(ctx: Context, ea: int, h: Header) -> BlockModel:
    if h.wosize < 2:
        raise CamleonAnalysisError(ea, f"object with wosize {h.wosize}")
    return ObjectBlock(ea, h, _words(ctx, ea, h.wosize))


@register(abi.Tag.ABSTRACT)
def _decode_abstract(ctx: Context, ea: int, h: Header) -> BlockModel:
    return Abstract(ea, h, ctx.reader.bytes(ea, h.wosize * ctx.reader.word_size))


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def analyze_object(
    reader: MemoryReader,
    ea: int,
    profile: abi.Profile = abi.DEFAULT_PROFILE,
    *,
    pointer_ranges: Sequence[tuple[int, int]] | None = None,
    max_wosize: int = DEFAULT_MAX_WOSIZE,
) -> BlockModel:
    """Decode the block whose first field is at ``ea``. Raises CamleonAnalysisError."""
    ws = reader.word_size
    if ws != profile.word_size:
        raise CamleonAnalysisError(ea, f"reader word size {ws} != profile {profile.word_size}")
    try:
        header = decode_header(reader.word(ea - ws))
    except ValueError as exc:
        raise CamleonAnalysisError(ea, f"cannot read header: {exc}") from None
    if header.wosize < 1 or header.wosize > max_wosize:
        raise CamleonAnalysisError(ea, f"implausible wosize {header.wosize}")
    handler = handler_for(header.tag)
    if handler is None:
        raise CamleonAnalysisError(ea, f"no handler for tag {header.tag}")
    ctx = Context(reader, profile, pointer_ranges)
    try:
        return handler(ctx, ea, header)
    except CamleonAnalysisError:
        raise
    except (ValueError, struct.error) as exc:
        raise CamleonAnalysisError(ea, f"tag {header.tag}: {exc}") from None


def classify(
    reader: MemoryReader,
    ea: int,
    profile: abi.Profile = abi.DEFAULT_PROFILE,
    *,
    pointer_ranges: Sequence[tuple[int, int]] | None = None,
    max_wosize: int = DEFAULT_MAX_WOSIZE,
) -> BlockModel | None:
    """Like :func:`analyze_object` but returns ``None`` for malformed/unreadable blocks."""
    try:
        return analyze_object(
            reader, ea, profile, pointer_ranges=pointer_ranges, max_wosize=max_wosize
        )
    except CamleonAnalysisError:
        return None


def classify_range(
    reader: MemoryReader,
    start: int,
    end: int,
    profile: abi.Profile = abi.DEFAULT_PROFILE,
    *,
    pointer_ranges: Sequence[tuple[int, int]] | None = None,
) -> list[BlockModel]:
    """Header-scan ``[start, end)`` (``src.core.scan``) and classify every static block found.

    Blocks that scan accepts but cannot be decoded are dropped. Handy for whole-program
    consumers (ProgramModel) that want typed objects without touching the IDB.
    """
    from src.core.scan import scan_static_blocks  # local: scan imports closure, not objects

    out: list[BlockModel] = []
    for cand in scan_static_blocks(reader, start, end, profile, pointer_ranges=pointer_ranges):
        obj = classify(reader, cand.ea, profile, pointer_ranges=pointer_ranges)
        if obj is not None:
            out.append(obj)
    return out
