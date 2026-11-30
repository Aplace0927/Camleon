"""Module block (``camlFoo``) field-name recovery (WP1.5). Pure: no ``ida_*`` (contract C1).

The module block of a unit is a tag-0 static block whose fields are the top-level bindings in
definition order (ABI doc section 5). The binary never stores the binding names, so they are
recovered from what the value of each field reveals:

1. **Closures** (the common case): the field holds a static closure; the symbol of the closure
   (flambda ``camlFoo.f_12_closure`` / alias ``camlFoo__f_450``) or of its code pointer
   (``camlFoo.f_276``, ``camlFoo__f_276`` on 5.0) carries the binding name once the unit prefix
   and the ``_NNN`` stamp are stripped. Anonymous functions (``fun_N``, ``anon_fn[..]``) carry
   none.
2. **Exceptions** (``exception Simple`` / extension constructors): an Object_tag block whose
   field 0 is the string ``"Unit.Simple"``; the last dotted component is the name.
3. Where the value is found: (a) the *image* (flambda, and constants: the module block is
   statically initialised, the words are addresses), or (b) the stores executed by
   ``camlFoo.entry`` (non-flambda: ``caml_initialize(&camlFoo + 8*i, v)`` after
   ``lea rdi, camlFoo; add rdi, 8*i``, runtime-allocated exception blocks
   ``lea rsi,[r15+8]; mov [rsi-8], hdr; lea rbx, <string>; mov [rsi], rbx``). :func:`simulate_entry`
   is a small linear register-state simulation of the entry function, not a decompiler: it
   forgets everything at branches, branch targets and calls.
4. Fallback ``field_<i>``: values computed at run time (``ref []``, results of calls, lazy
   values, sub-module blocks, ints, strings) have no name in the binary.

What degrades on stripped binaries: local data labels (``camlFoo.23``) disappear but the
addresses are the same and everything above reads memory/instructions, not names; function
symbols are global and stay in ``.dynsym``. Only the *function names* (global) are needed.

Ref: asmcomp/cmm_helpers.ml (module block / entry), middle_end/compilenv.ml (symbols),
docs/02-ocaml5-amd64-abi.md sections 5, 6, 11, 12.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from src.core import abi, cnames
from src.core.closinfo import decode_closinfo
from src.core.errors import CamleonAnalysisError
from src.core.header import read_header
from src.core.insn import Insn, OpKind, Operand
from src.core.mangling import SymKind, parse_symbol
from src.core.memory import MemoryReader

TYPE_PREFIX = "OCamlModule_"
FALLBACK_PREFIX = "field_"

# Field kinds (what the value of the field is)
K_CLOSURE = "closure"
K_EXCEPTION = "exception"
K_STRING = "string"
K_BLOCK = "block"
K_INT = "int"
K_UNKNOWN = "unknown"

# Name sources
S_CLOSURE_SYM = "closure-symbol"
S_CODE_SYM = "code-symbol"
S_EXN_STRING = "exception-string"
S_FALLBACK = "fallback"
S_USER = "user"
S_SCOPE = "scope"  # Phase 2 / S4: a frametable scope (``Unit.Outer`` -> ``Outer``), -g builds only

_ANON_NAMES = frozenset({"fun", "Pmakeblock", "Pccall", "const_block", "apply_arg"})
_MAX_STRING = 256


def type_name(unit: str) -> str:
    """IDA struct name of a unit's module block (contract C6 prefix ``OCamlModule_``)."""
    return TYPE_PREFIX + unit


def fallback_name(index: int) -> str:
    return f"{FALLBACK_PREFIX}{index}"


# --------------------------------------------------------------------------- name hygiene

_OP_CHARS = {
    "!": "bang", "$": "dollar", "%": "pct", "&": "amp", "*": "star", "+": "plus", "-": "minus",
    "/": "slash", ":": "colon", "<": "lt", "=": "eq", ">": "gt", "?": "qmark", "@": "at",
    "^": "caret", "|": "bar", "~": "tilde", ".": "dot", "#": "hash", "'": "q",
}  # fmt: skip

# Names IDA's type parser rejects as a member: the single list lives in src.core.cnames.
_RESERVED = cnames.RESERVED


def sanitize_field_name(name: str) -> str:
    """Valid C member name for an OCaml binding name; ``""`` if nothing usable remains.

    Operator characters are spelled out (``>>=`` -> ``op_gt_gt_eq``), the rest becomes ``_``.
    """
    if not name:
        return ""
    if all(not (c.isalnum() or c == "_") for c in name):
        words = [_OP_CHARS.get(c, "x") for c in name]
        return "op_" + "_".join(words)
    out = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if out[0].isdigit():
        out = "_" + out
    if out.startswith("__"):
        out = "u" + out
    out = cnames.safe_name(out)
    return out


# --------------------------------------------------------------------------- name sources


def binding_name_from_symbol(raw: str, unit: str, *, prefer_sep: str | None = None) -> str | None:
    """Binding name carried by a function/closure symbol of ``unit``, else ``None``.

    ``camlFoo.risky_276`` / ``camlFoo__risky_276`` / ``camlFoo.risky_44_closure`` ->
    ``risky``. Symbols of other units (``let f = List.map`` aliases), anonymous functions
    (``fun_N``, ``anon_fn[..]``) and compiler temporaries (``Pmakeblock``) give ``None``.
    """
    sym = parse_symbol(raw, prefer_sep=prefer_sep)
    if sym.unit != unit:
        return None
    if sym.kind not in (SymKind.FUNCTION, SymKind.FLAMBDA_CLOSURE, SymKind.FLAMBDA_CONST):
        return None
    name = sym.name
    if not name or name in _ANON_NAMES or name.startswith("anon_fn"):
        return None
    return name


def exception_name_from_string(text: str) -> str | None:
    """``"S03_exn.Simple"`` -> ``Simple`` (the constructor's printed path, last component).

    Ref: translcore/translprim ``Lconst (Const_base (Const_string (path)))`` of
    ``Translcore.transl_extension_constructor``: the name is the dotted path of the unit.
    """
    if not text or not text.isprintable():
        return None
    last = text.rsplit(".", 1)[-1]
    return last if last and (last[0].isalpha() or last[0] == "_") else None


@dataclass(frozen=True, slots=True)
class Hint:
    """Evidence for one field: a symbol name (``kind='symbol'``), an exception string
    (``'exception'``) or an already clean name from a frametable scope (``'scope'``, S4)."""

    index: int
    kind: str  # "symbol" | "exception"
    text: str


@dataclass(frozen=True, slots=True)
class ModuleField:
    index: int
    name: str
    source: str  # S_* constant
    kind: str = K_UNKNOWN  # K_* constant: what the field's value is
    value: int | None = None  # address of the static value, when known

    @property
    def recovered(self) -> bool:
        """True when the name is a real binding name (not the ``field_<i>`` fallback)."""
        return self.source not in (S_FALLBACK,)

    @property
    def offset(self) -> int:
        return self.index * abi.WORD_SIZE


def name_fields(
    unit: str,
    nfields: int,
    hints: Iterable[Hint],
    *,
    prefer_sep: str | None = None,
    kinds: Mapping[int, tuple[str, int | None]] | None = None,
    keep: Mapping[int, str] | None = None,
) -> list[ModuleField]:
    """Turn evidence into a unique, valid field list of exactly ``nfields`` entries.

    ``hints`` per index are tried in order (first usable wins). ``kinds`` gives
    ``index -> (kind, value address)`` for fields without usable name. ``keep`` forces names
    (user renames, source ``S_USER``). Duplicate names get ``_<index>`` appended (shadowed
    top-level bindings are legal OCaml); every name is a valid, unique C member name.
    """
    kinds = kinds or {}
    keep = keep or {}
    by_index: dict[int, list[Hint]] = {}
    for h in hints:
        by_index.setdefault(h.index, []).append(h)
    chosen: list[tuple[str, str]] = []  # (name, source)
    for i in range(nfields):
        name, source = "", S_FALLBACK
        if i in keep:
            name, source = keep[i], S_USER
        else:
            for h in by_index.get(i, ()):
                if h.kind == "symbol":
                    raw = binding_name_from_symbol(h.text, unit, prefer_sep=prefer_sep)
                    src = S_CLOSURE_SYM if h.text.endswith("_closure") else S_CODE_SYM
                elif h.kind == "exception":
                    raw = exception_name_from_string(h.text)
                    src = S_EXN_STRING
                elif h.kind == "scope":
                    raw, src = h.text, S_SCOPE
                else:
                    continue
                clean = sanitize_field_name(raw) if raw else ""
                if clean:
                    name, source = clean, src
                    break
        chosen.append((name, source))
    # uniqueness: keep the first holder of a name, suffix the others (also reserved fallbacks)
    used: set[str] = {n for n, s in chosen if n and s == S_USER}
    out: list[ModuleField] = []
    for i, (name, source) in enumerate(chosen):
        if source == S_USER:
            final = name
        else:
            final = name or fallback_name(i)
            if name and final in used:
                final = f"{name}_{i}"
            while final in used:
                final += "_"
        used.add(final)
        kind, value = kinds.get(i, (K_UNKNOWN, None))
        out.append(ModuleField(i, final, source, kind, value))
    return out


# --------------------------------------------------------------------------- value description


@dataclass(frozen=True, slots=True)
class Word:
    """One word of a block / one argument register as the entry simulation saw it (Phase 2 / S4).

    ``kind``: ``imm`` (``a`` = the word), ``fld`` (copy of module slot ``a``), ``ldf`` (word ``b`` of
    the block held in module slot ``a``: ``include`` copies), ``ldg`` (load from the static
    address ``a``: a field of another unit's module block), ``addr`` (static address ``a``),
    ``ret`` (result of the call at ``a``), ``blk`` (an inline-allocated block), ``?``.
    """

    kind: str
    a: int = 0
    b: int = 0
    words: tuple["Word", ...] = ()  # ``blk``: the words of the allocated block (one level)


@dataclass(frozen=True, slots=True)
class ValueInfo:
    """What a module-field value turned out to be.

    The first three fields are the WP1.5 contract. The rest (WP3.5, all defaulted, so existing
    constructors keep working) describe *where* the value came from for the initialisation view:
    ``origin`` is ``"static"`` (an address in the image), ``"imm"``, ``"alloc"`` (block built
    inline in the entry), ``"call"`` (return value of a call: ``callee``, ``origin_ea``),
    ``"field"`` (copy of another module field, ``refs``) or ``""``.
    """

    kind: str = K_UNKNOWN
    value: int | None = None
    hints: tuple[Hint, ...] = ()
    origin: str = ""
    callee: str = ""  # symbol of the called function (origin "call"), "" if indirect/unknown
    origin_ea: int | None = None  # address of the producing call
    detail: str = ""  # short human description ("int 41", "block tag 0, 2 words")
    refs: tuple[int, ...] = ()  # module-field indices read into an inline-allocated block
    arity: int | None = None  # closures: closinfo arity (negative = tupled)
    code: int | None = None  # closures: address of the code pointer
    tag: int | None = None  # blocks: tag
    size: int | None = None  # blocks: size in words
    # Phase 2 / S4 (defaulted): the words of an inline-allocated block, the argument registers
    # (rax, rbx, rdi, rsi) of a call whose result this is; for ``origin == "alloc"`` ``origin_ea``
    # is the allocating call (``caml_allocN``), whose return address carries the frametable
    # debuginfo (the scope the block was built in).
    words: tuple[Word, ...] = ()
    args: tuple[Word, ...] = ()


@dataclass(frozen=True, slots=True)
class StoreSite:
    """The instruction that stores a value into module field ``index`` during the entry."""

    index: int
    ea: int  # the ``call caml_initialize`` (or the direct ``mov``)
    info: ValueInfo


@dataclass(frozen=True, slots=True)
class CallSite:
    """A call executed by the entry function (``name`` is ``""`` for indirect calls)."""

    ea: int
    target: int | None
    name: str
    indirect: bool = False


@dataclass(slots=True)
class EntryTrace:
    """Optional out-parameter of :func:`simulate_entry` (WP3.5): store sites and call list."""

    stores: dict[int, StoreSite] = field(default_factory=dict)
    calls: list[CallSite] = field(default_factory=list)


def read_ocaml_string(reader: MemoryReader, ea: int, limit: int = _MAX_STRING) -> str | None:
    """Content of the OCaml string block at ``ea``, ``None`` if not a string block.

    UTF-8 when the bytes are valid UTF-8 (OCaml source literals usually are), else latin-1 so every
    byte still shows."""
    try:
        h = read_header(reader, ea)
        if h.tag != abi.Tag.STRING or h.wosize == 0:
            return None
        ws = reader.word_size
        total = h.wosize * ws
        pad = reader.byte(ea + total - 1)
        length = total - 1 - pad
        if length < 0 or length > total or length > limit:
            return None
        data = reader.bytes(ea, length)
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return data.decode("latin-1")
    except (CamleonAnalysisError, ValueError):
        return None


def _name_at(reader: MemoryReader, ea: int) -> str:
    try:
        return reader.name(ea)
    except CamleonAnalysisError:
        return ""


def describe_static_value(
    reader: MemoryReader, index: int, ea: int, names: Mapping[int, str] | None = None
) -> ValueInfo:
    """Classify the static value at address ``ea`` stored in field ``index``.

    ``names`` optionally overrides ``reader.name`` (``ea -> symbol``). Never raises on
    malformed memory: returns ``ValueInfo(K_UNKNOWN)``.
    """

    def sym(a: int) -> str:
        return (names.get(a, "") if names is not None else "") or _name_at(reader, a)

    ws = reader.word_size
    try:
        h = read_header(reader, ea)
    except (CamleonAnalysisError, ValueError):
        return ValueInfo(K_UNKNOWN, ea)
    hints: list[Hint] = []
    try:
        if h.tag in (abi.Tag.CLOSURE, abi.Tag.INFIX):
            # closure symbol (flambda) first, then the real code pointer's symbol
            if sym(ea):
                hints.append(Hint(index, "symbol", sym(ea)))
            code = reader.word(ea)
            info = decode_closinfo(reader.word(ea + ws))
            if info.has_full_app_field:
                code = reader.word(ea + 2 * ws)
            if sym(code):
                hints.append(Hint(index, "symbol", sym(code)))
            return ValueInfo(
                K_CLOSURE, ea, tuple(hints), origin="static", arity=info.arity, code=code
            )
        if h.tag == abi.Tag.OBJECT and h.wosize >= 1:
            text = read_ocaml_string(reader, reader.word(ea))
            if text is not None:
                hints.append(Hint(index, "exception", text))
                return ValueInfo(K_EXCEPTION, ea, tuple(hints), origin="static", detail=text)
            return ValueInfo(K_BLOCK, ea, origin="static", tag=h.tag, size=h.wosize)
        if h.tag == abi.Tag.STRING:
            return ValueInfo(K_STRING, ea, origin="static", tag=h.tag, size=h.wosize)
    except (CamleonAnalysisError, ValueError):
        return ValueInfo(K_UNKNOWN, ea)
    return ValueInfo(K_BLOCK, ea, origin="static", tag=h.tag, size=h.wosize)


def static_module_values(
    reader: MemoryReader, block_ea: int, nfields: int, names: Mapping[int, str] | None = None
) -> dict[int, ValueInfo]:
    """Values present in the *image* of the module block (flambda, statically built fields).

    A word that is odd is an int (placeholder ``1``): skipped. An even non-zero word is a
    pointer and is described via :func:`describe_static_value`.
    """
    ws = reader.word_size
    out: dict[int, ValueInfo] = {}
    for i in range(nfields):
        try:
            w = reader.word(block_ea + i * ws)
        except CamleonAnalysisError:
            continue
        if w == 0 or w & 1:
            continue
        info = describe_static_value(reader, i, w, names)
        if info.kind != K_UNKNOWN:
            out[i] = info
    return out


# --------------------------------------------------------------------------- entry simulation

# symbolic register values: ("addr", ea) | ("imm", n) | ("alloc", epoch, offset)
_Val = tuple
_KEEP_REGS = frozenset({"r14", "r15", "rsp"})
# amd64 SysV callee-saved registers that OCaml also uses (proc.ml: rbx/r12/r13 are argument
# registers, rbp is a general one; 5.0 keeps its pre-call rsp in rbp, 5.1+ in rbx, which is
# overwritten explicitly so the simulation sees it as unknown): a call into the C runtime keeps them. OCaml callees
# (``camlFoo.f_12``, ``caml_applyN``...) destroy every register.
_C_CALLEE_SAVED = ("rbx", "r12", "r13", "rbp")
_OCAML_HELPER_RE = re.compile(r"^caml_(apply|curry|tuplify|send|call_)")
# runtime allocation entry points that preserve all registers (runtime/amd64.S caml_allocN & co)
_ALLOC_HELPER_RE = re.compile(r"^caml_(alloc\d*|allocN|call_gc)(@PLT)?$")


def _is_c_runtime_call(callee: str) -> bool:
    n = callee.removeprefix(".").removeprefix("j_")
    return n.startswith("caml_") and not _OCAML_HELPER_RE.match(n)


_NO_WRITE = frozenset(
    {"cmp", "test", "push", "nop", "jmp", "call", "ret", "int3", "ud2", "bt"}
)  # fmt: skip


def _resolve(
    op: Operand, regs: dict[str, _Val | None]
) -> _Val | None:
    """Symbolic absolute value of a MEM operand's *address* (``("addr"|"alloc", ...)``)."""
    if op.kind is not OpKind.MEM or op.index:
        return None
    if op.target is not None and not op.base:
        return ("addr", op.target)
    base = regs.get(op.base) if op.base else None
    if base is None:
        return None
    if base[0] == "addr":
        return ("addr", base[1] + op.disp)
    if base[0] == "alloc":
        return ("alloc", base[1], base[2] + op.disp)
    return None


def _value_of(op: Operand, regs: dict[str, _Val | None]) -> _Val | None:
    if op.kind is OpKind.REG:
        return regs.get(op.reg)
    if op.kind is OpKind.IMM:
        return ("imm", op.imm)
    return None


def _word_of(val: _Val | None, heap: Mapping[tuple[int, int], _Val | None] | None = None) -> Word:
    """Word description of a symbolic register value (``heap``: expands one allocated block)."""
    if val is None:
        return Word("?")
    k = val[0]
    if k in ("imm", "fld", "addr", "ldg"):
        return Word(k, val[1])
    if k == "ldf":
        return Word("ldf", val[1], val[2])
    if k == "ret":
        return Word("ret", val[1])
    if k == "alloc":
        if heap is not None:
            hdr = heap.get((val[1], val[2] - abi.WORD_SIZE))
            if hdr is not None and hdr[0] == "imm":
                n = (hdr[1] & abi.WORD_MASK) >> abi.HEADER_WOSIZE_SHIFT
                if 0 < n <= 64:
                    return Word(
                        "blk",
                        words=tuple(
                            _word_of(heap.get((val[1], val[2] + i * abi.WORD_SIZE))) for i in range(n)
                        ),
                    )
        return Word("blk")
    return Word("?")


_ARG_REGS = ("rax", "rbx", "rdi", "rsi")  # first OCaml integer arguments (proc.ml)


def simulate_entry(
    insns: Sequence[Insn],
    block_ea: int,
    nfields: int,
    reader: MemoryReader,
    names: Mapping[int, str],
    trace: EntryTrace | None = None,
) -> dict[int, ValueInfo]:
    """Which value does ``camlFoo.entry`` store into field ``i`` of the module block?

    Recognised stores (first store per field wins): ``caml_initialize(rdi=&camlFoo+8i, rsi=v)``
    and a direct ``mov [camlFoo+8i], v``. ``v`` is a static address (described through
    :func:`describe_static_value`), an int, or a block allocated inline in the entry whose
    header/field-0 stores are seen (Object_tag with a string -> exception). Everything else is
    ``K_UNKNOWN``. Linear: state is dropped at branches, branch targets and calls.

    ``trace`` (WP3.5, optional) collects, without changing the result: the store site of each
    field (:class:`StoreSite`), every call (:class:`CallSite`), and richer :class:`ValueInfo`
    for run-time values (call results, module-field copies, inline-allocated blocks).
    """
    ws = reader.word_size
    block_end = block_ea + nfields * ws
    targets = {t for i in insns if (t := i.branch_target) is not None}
    regs: dict[str, _Val | None] = {}
    heap: dict[tuple[int, int], _Val | None] = {}
    epoch = 0
    epoch_call: dict[int, int] = {}  # epoch -> the call that opened it (the allocation call)
    out: dict[int, ValueInfo] = {}
    cur_ea = 0

    def record(addr: int, val: _Val | None) -> None:
        if not (block_ea <= addr < block_end) or (addr - block_ea) % ws:
            return
        idx = (addr - block_ea) // ws
        if idx in out and out[idx].kind != K_UNKNOWN:
            return
        out[idx] = _describe_sym(val)
        if trace is not None:
            trace.stores[idx] = StoreSite(idx, cur_ea, out[idx])

    def _describe_sym(val: _Val | None) -> ValueInfo:
        if val is None:
            return ValueInfo(K_UNKNOWN)
        if val[0] == "imm":
            n = val[1]
            text = f"int {n >> 1}" if n & 1 else f"raw 0x{n & abi.WORD_MASK:X}"
            return ValueInfo(K_INT, origin="imm", detail=text)
        if val[0] == "addr":
            return describe_static_value(reader, 0, val[1], names)
        if val[0] == "ret":
            call_ea, callee = val[1], val[2]
            return ValueInfo(
                K_UNKNOWN, origin="call", callee=callee, origin_ea=call_ea,
                detail=f"result of {callee}" if callee else "result of an indirect call",
                args=val[3] if len(val) > 3 else (),
            )  # fmt: skip
        if val[0] == "fld":
            return ValueInfo(K_UNKNOWN, origin="field", refs=(val[1],), detail=f"field {val[1]}")
        if val[0] == "ldf":
            return ValueInfo(
                K_UNKNOWN, origin="fieldword", refs=(val[1],), size=val[2],
                detail=f"word {val[2]} of field {val[1]}",
            )  # fmt: skip
        if val[0] == "ldg":
            return ValueInfo(K_UNKNOWN, origin="global", value=val[1], detail=f"load 0x{val[1]:X}")
        if val[0] == "alloc":
            _, ep, off = val
            hdr = heap.get((ep, off - ws))
            f0 = heap.get((ep, off))
            if hdr and hdr[0] == "imm":
                tag = hdr[1] & abi.HEADER_TAG_MASK
                if tag == abi.Tag.OBJECT and f0 and f0[0] == "addr":
                    text = read_ocaml_string(reader, f0[1])
                    if text is not None:
                        return ValueInfo(
                            K_EXCEPTION, None, (Hint(0, "exception", text),),
                            origin="alloc", detail=text, tag=tag,
                        )  # fmt: skip
                wosize = (hdr[1] & abi.WORD_MASK) >> abi.HEADER_WOSIZE_SHIFT
                refs = tuple(
                    v[1] for k in range(wosize) if (v := heap.get((ep, off + k * ws))) and v[0] == "fld"
                )  # fmt: skip
                words = tuple(_word_of(heap.get((ep, off + k * ws))) for k in range(wosize))
                return ValueInfo(
                    K_BLOCK, origin="alloc", refs=refs, tag=tag, size=wosize,
                    detail=f"block tag {tag}, {wosize} word(s)",
                    origin_ea=epoch_call.get(ep), words=words,
                )  # fmt: skip
            return ValueInfo(K_BLOCK, origin="alloc")
        return ValueInfo(K_UNKNOWN)

    for ins in insns:
        cur_ea = ins.ea
        if ins.ea in targets:
            regs.clear()
        m = ins.mnem
        ops = ins.operands
        if m == "call":
            callee = names.get(ins.branch_target or -1, "").removesuffix("@PLT")
            if trace is not None:
                trace.calls.append(
                    CallSite(ins.ea, ins.branch_target, callee, indirect=ins.branch_target is None)
                )
            if callee.removeprefix(".").removeprefix("j_") == "caml_initialize":
                dst, val = regs.get("rdi"), regs.get("rsi")
                if dst is not None and dst[0] == "addr":
                    record(dst[1], val)
            if _ALLOC_HELPER_RE.match(callee.removeprefix(".").removeprefix("j_")):
                # caml_allocN / caml_call_gc save every register (amd64.S): only the young pointer
                # moves, so values held across an allocation (a functor argument) survive it
                epoch += 1
                epoch_call[epoch] = ins.ea
                continue
            keep_regs = _C_CALLEE_SAVED if _is_c_runtime_call(callee) else ()
            args = tuple(_word_of(regs.get(r), heap) for r in _ARG_REGS)
            saved = {r: regs[r] for r in keep_regs if r in regs}
            regs.clear()
            regs.update(saved)
            regs["rax"] = ("ret", ins.ea, callee, args)
            epoch += 1
            epoch_call[epoch] = ins.ea
            continue
        if ins.is_branch:  # jmp / jcc / ret
            regs.clear()
            continue
        if m == "mov" and len(ops) == 2:
            dst, src = ops
            if dst.kind is OpKind.REG:
                base_val = regs.get(src.base) if src.kind is OpKind.MEM and src.base else None
                regs[dst.reg] = _value_of(src, regs)
                if src.kind is OpKind.MEM:  # load of one of this module's own fields
                    a = _resolve(src, {**regs, src.base: base_val} if src.base else regs)
                    if a is not None and a[0] == "addr" and block_ea <= a[1] < block_end:
                        if (a[1] - block_ea) % ws == 0:
                            regs[dst.reg] = ("fld", (a[1] - block_ea) // ws)
                    elif a is not None and a[0] == "alloc":
                        regs[dst.reg] = heap.get((a[1], a[2]))  # read back a word just stored
                    elif a is not None and a[0] == "addr":
                        regs[dst.reg] = ("ldg", a[1])  # a field of another static block
                    elif not src.index and src.base and src.disp % ws == 0:
                        b = base_val
                        if b is not None and b[0] == "fld" and src.disp >= 0:
                            regs[dst.reg] = ("ldf", b[1], src.disp // ws)
            elif dst.kind is OpKind.MEM:
                addr = _resolve(dst, regs)
                val = _value_of(src, regs)
                if addr is not None:
                    if addr[0] == "addr":
                        record(addr[1], val)
                    else:
                        heap[(addr[1], addr[2])] = val
            continue
        if m == "lea" and len(ops) == 2 and ops[0].kind is OpKind.REG:
            src = ops[1]
            if src.kind is OpKind.MEM and src.base == "r15" and not src.index:
                regs[ops[0].reg] = ("alloc", epoch, src.disp)
            else:
                regs[ops[0].reg] = _resolve(src, regs)
            continue
        if m in ("add", "sub") and len(ops) == 2 and ops[0].kind is OpKind.REG:
            dst, src = ops
            cur = regs.get(dst.reg)
            if cur is not None and src.kind is OpKind.IMM:
                d = src.imm if m == "add" else -src.imm
                regs[dst.reg] = (
                    ("addr", cur[1] + d) if cur[0] == "addr"
                    else ("alloc", cur[1], cur[2] + d) if cur[0] == "alloc"
                    else ("imm", cur[1] + d) if cur[0] == "imm"
                    else None
                )  # fmt: skip
            else:
                regs[dst.reg] = None
            if dst.reg == "r15":  # young pointer moved: later lea [r15+..] is a new block
                epoch += 1
            continue
        if m not in _NO_WRITE and ops and ops[0].kind is OpKind.REG:
            regs[ops[0].reg] = None
    return out


# --------------------------------------------------------------------------- analysis driver


def module_block_size(reader: MemoryReader, block_ea: int) -> int:
    """Number of fields of the module block (header at ``block_ea - 8``)."""
    h = read_header(reader, block_ea)
    if h.tag != 0:
        raise CamleonAnalysisError(block_ea, f"module block has tag {h.tag}, expected 0")
    return h.wosize


def module_values(
    reader: MemoryReader,
    block_ea: int,
    nfields: int,
    entry_insns: Sequence[Insn] = (),
    names: Mapping[int, str] | None = None,
    trace: EntryTrace | None = None,
) -> tuple[dict[int, ValueInfo], dict[int, ValueInfo]]:
    """``(static, stored)``: what the image and the entry simulation say about each field."""
    names = names if names is not None else {}
    static = static_module_values(reader, block_ea, nfields, names or None)
    stored = (
        simulate_entry(entry_insns, block_ea, nfields, reader, names, trace) if entry_insns else {}
    )
    return static, stored


def best_values(
    static: Mapping[int, ValueInfo], stored: Mapping[int, ValueInfo], nfields: int
) -> dict[int, ValueInfo]:
    """One :class:`ValueInfo` per field: the image value when there is one, else the stored one."""
    out: dict[int, ValueInfo] = {}
    for i in range(nfields):
        v = static.get(i) or stored.get(i)
        if v is not None:
            out[i] = v
    return out


def analyze_module_block(
    reader: MemoryReader,
    unit: str,
    block_ea: int,
    entry_insns: Sequence[Insn] = (),
    names: Mapping[int, str] | None = None,
    *,
    prefer_sep: str | None = None,
    keep: Mapping[int, str] | None = None,
    extra_hints: Iterable[Hint] = (),
    values: tuple[Mapping[int, ValueInfo], Mapping[int, ValueInfo]] | None = None,
) -> list[ModuleField]:
    """Recover the field list of ``camlUnit`` (no mutation).

    Evidence order: values in the image, then values stored by ``entry_insns``, then
    ``extra_hints`` (S4: names of sub-modules and functor results from frametable scopes).
    ``values`` = ``(static, stored)`` of :func:`module_values` when the caller already has them.
    """
    nfields = module_block_size(reader, block_ea)
    names = names if names is not None else {}
    if values is not None:
        static, stored = values
    else:
        static, stored = module_values(reader, block_ea, nfields, entry_insns, names)
    hints: list[Hint] = []
    kinds: dict[int, tuple[str, int | None]] = {}
    for i in range(nfields):
        for src in (static.get(i), stored.get(i)):
            if src is None:
                continue
            hints.extend(Hint(i, h.kind, h.text) for h in src.hints)
            if i not in kinds or kinds[i][0] == K_UNKNOWN:
                kinds[i] = (src.kind, src.value)
    hints.extend(extra_hints)
    return name_fields(unit, nfields, hints, prefer_sep=prefer_sep, kinds=kinds, keep=keep)
