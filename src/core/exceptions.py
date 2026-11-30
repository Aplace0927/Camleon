"""Exceptions as values (Phase 2 / S2). Pure: no ``ida_*`` (contract C1).

What the binary contains (ABI doc section 3 and 11; ``asmcomp/cmm_helpers.ml``):

* an *exception constructor* (``exception E of ...``) is an Object_tag (248) block
  ``[name : string "Unit.E"; id : int]``. Predefined ones (``Not_found`` ...) are static data
  ``caml_exn_<Name>`` (``name`` = ``"Not_found"``); user ones are allocated at run time by
  ``camlUnit.entry`` (``caml_fresh_oo_id``) and stored in a module-block field, or (flambda) are
  static blocks;
* an exception *value* without arguments is the constructor block itself; with arguments it is a
  tag-0 block ``[constructor; arg1; ...; argN]`` (so ``Exn_id(e)`` is field 0 and the ``k``-th
  argument, counted from 0, is field ``k + 1``);
* ``raise``/``reraise`` call ``caml_raise_exn``/``caml_reraise_exn`` with the value in ``rax``; a
  handler matches by physical equality on the constructor.

This module recognises the constructor from an address (:func:`resolve_block`: the block
itself; :func:`resolve_slot`: a word that holds the block, i.e. a module field), names it, and
computes which calls a ``try`` handler covers (:func:`try_coverage`). The Hex-Rays view that uses
it is ``src/modules/hexrays_exn.py``.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from src.core import abi
from src.core.errors import CamleonAnalysisError
from src.core.gcblocks import Block, blocks_from_insns
from src.core.header import read_header
from src.core.insn import Insn
from src.core.memory import MemoryReader
from src.core.modblock import K_EXCEPTION, ModuleField, read_ocaml_string
from src.core.patterns import Kind, Match

STDLIB_UNIT = "Stdlib"


# --------------------------------------------------------------------------- names


@dataclass(frozen=True, slots=True)
class ExnRef:
    """A recognised exception constructor."""

    name: str  # last component, e.g. ``My_error``
    qualifier: str = ""  # module path before it (``Fun`` in ``Fun.Finally_raised``), ``""`` if none
    predefined: bool = False  # ``caml_exn_<name>`` / Stdlib re-export of one

    def display(self, own_unit: str = "") -> str:
        """``Name`` or ``Module.Name``; the qualifier is dropped for the function's own unit."""
        q = normalize_qualifier(self.qualifier)
        if not q or q == normalize_qualifier(own_unit):
            return self.name
        return f"{q}.{self.name}"


def normalize_qualifier(q: str) -> str:
    """``Stdlib__Fun`` / ``Stdlib.Fun`` -> ``Fun``; ``Stdlib`` -> ``""``; ``A__B`` -> ``A.B``."""
    q = q.replace("__", ".")
    if q == STDLIB_UNIT:
        return ""
    if q.startswith(STDLIB_UNIT + "."):
        q = q[len(STDLIB_UNIT) + 1 :]
    return q


def predef_name(symbol: str) -> str | None:
    """``caml_exn_Not_found`` -> ``Not_found`` (any ``caml_exn_<Ident>``), else ``None``."""
    pre = abi.PREDEF_EXN_SYMBOL_PREFIX
    if symbol.startswith(pre) and len(symbol) > len(pre):
        rest = symbol[len(pre) :]
        if rest[0].isalpha() and all(c.isalnum() or c == "_" for c in rest):
            return rest
    return None


def split_exception_string(text: str) -> tuple[str, str] | None:
    """``"Unit.Sub.E"`` -> ``("Unit.Sub", "E")``; ``"Not_found"`` -> ``("", "Not_found")``."""
    if not text or not text.isprintable():
        return None
    qual, _, last = text.rpartition(".")
    if not last or not (last[0].isalpha() or last[0] == "_"):
        return None
    return qual, last


# --------------------------------------------------------------------------- recognition


def _word(reader: MemoryReader, ea: int) -> int | None:
    try:
        return reader.word(ea)
    except (CamleonAnalysisError, ValueError):
        return None


def resolve_block(reader: MemoryReader, ea: int) -> ExnRef | None:
    """The constructor whose block starts at ``ea`` (``&caml_exn_X``, flambda static block)."""
    try:
        h = read_header(reader, ea)
        if h.tag != abi.Tag.OBJECT or h.wosize < 1:
            return None
        text = read_ocaml_string(reader, reader.word(ea))
        sym = predef_name(reader.name(ea))
    except (CamleonAnalysisError, ValueError):
        return None
    parts = split_exception_string(text) if text is not None else None
    if sym is not None:
        return ExnRef(sym, "", True)
    if parts is None:
        return None
    return ExnRef(parts[1], parts[0], parts[0] == "" and parts[1] in abi.PREDEF_EXCEPTIONS)


# ``ea`` -> (unit name, module block address, fields) of the module block containing ``ea``.
FieldLookup = Callable[[int], "tuple[str, int, Sequence[ModuleField]] | None"]


def resolve_slot(
    reader: MemoryReader, ea: int, fields_of: FieldLookup | None = None
) -> ExnRef | None:
    """The constructor held by the word at ``ea`` (a module-block field), else ``None``.

    1. the image already holds a pointer to a constructor block (flambda static module blocks);
    2. the word is a module field that the module-block analysis (``src.core.modblock``) found
       to be an exception (``fields_of`` finds the unit/fields owning ``ea``).
    """
    w = _word(reader, ea)
    if w is not None and w > 1 and w & (reader.word_size - 1) == 0:
        found = resolve_block(reader, w)
        if found is not None:
            return found
    if fields_of is None:
        return None
    owner = fields_of(ea)
    if owner is None:
        return None
    unit, block, fields = owner
    idx, rem = divmod(ea - block, abi.WORD_SIZE)
    if rem or not 0 <= idx < len(fields):
        return None
    f = fields[idx]
    if f.kind != K_EXCEPTION or not f.recovered:
        return None
    return ExnRef(
        f.name, unit, unit == STDLIB_UNIT and f.name in abi.PREDEF_EXCEPTIONS
    )


def arg_index(field_index: int) -> int | None:
    """Argument number (from 0) stored in block field ``field_index`` of an exception value."""
    return field_index - 1 if field_index >= 1 else None


# ``Match_failure`` / ``Assert_failure`` carry a static ``(file, line, column)`` triple.
LOCATION_EXCEPTIONS = frozenset({"Match_failure", "Assert_failure"})


def decode_location(reader: MemoryReader, ea: int) -> tuple[str, int, int] | None:
    """``(file, line, col)`` of the static triple block at ``ea`` (runtime/caml/fail.h), if any."""
    try:
        h = read_header(reader, ea)
        if h.tag != 0 or h.wosize != 3:
            return None
        text = read_ocaml_string(reader, reader.word(ea))
        line, col = reader.word(ea + abi.WORD_SIZE), reader.word(ea + 2 * abi.WORD_SIZE)
    except (CamleonAnalysisError, ValueError):
        return None
    if text is None or not (line & 1 and col & 1):
        return None
    return text, line >> 1, col >> 1


@dataclass(frozen=True, slots=True)
class StaticArg:
    """One decoded argument of a statically allocated exception value."""

    kind: str  # "int" | "str" | "loc" | "exn"
    value: object  # int | str | (file, line, col) | (ExnRef, tuple[StaticArg, ...])


def decode_static_value(
    reader: MemoryReader, ea: int, depth: int = 3
) -> tuple[ExnRef, tuple[StaticArg, ...]] | None:
    """An exception *value with arguments* that the compiler allocated statically.

    ``raise (Invalid_argument "first")`` / ``assert false`` with constant arguments compile to
    a static tag-0 block ``[constructor; arg1; ...]`` (flambda and closed constants). Every
    argument must be a tagged int, a string, a location triple or (``Wrapped (Failure "x")``, up to
    ``depth`` levels) another such value, else ``None``.
    """
    try:
        h = read_header(reader, ea)
        if h.tag != 0 or not 2 <= h.wosize <= 16:
            return None
    except (CamleonAnalysisError, ValueError):
        return None
    ws = reader.word_size
    head = _word(reader, ea)
    if head is None or head & 1:
        return None
    ctor = resolve_block(reader, head)
    if ctor is None:
        return None
    args: list[StaticArg] = []
    for i in range(1, h.wosize):
        w = _word(reader, ea + i * ws)
        if w is None:
            return None
        if w & 1:
            v = w >> 1
            if v >> (8 * ws - 2):  # sign: the word is 63-bit two's complement
                v -= 1 << (8 * ws - 1)
            args.append(StaticArg("int", v))
            continue
        text = read_ocaml_string(reader, w)
        loc = decode_location(reader, w) if text is None else None
        inner = decode_static_value(reader, w, depth - 1) if text is None and loc is None and depth > 0 else None
        if text is not None:
            args.append(StaticArg("str", text))
        elif loc is not None:
            args.append(StaticArg("loc", loc))
        elif inner is not None:
            args.append(StaticArg("exn", inner))
        else:
            return None
    return ctor, tuple(args)


# --------------------------------------------------------------------------- try coverage


@dataclass(frozen=True, slots=True)
class TryCoverage:
    """Which instructions each ``try`` of a function protects.

    * ``handlers``   -- push address -> handler address, in address order;
    * ``innermost``  -- address of *every call instruction* inside a ``try`` body -> push address
      of the innermost enclosing ``try`` (a raise in it lands in that handler);
    * ``nested_in``  -- push address -> push address of the directly enclosing ``try``.
    """

    handlers: Mapping[int, int]
    innermost: Mapping[int, int]
    nested_in: Mapping[int, int | None]

    def calls_of(self, push_ea: int) -> list[int]:
        """Call instructions whose innermost handler is ``push_ea`` (ascending)."""
        return sorted(c for c, p in self.innermost.items() if p == push_ea)

    def enclosing(self, push_ea: int) -> list[int]:
        """Pushes of the ``try`` blocks around ``push_ea``, innermost first."""
        out: list[int] = []
        cur = self.nested_in.get(push_ea)
        while cur is not None and cur not in out:
            out.append(cur)
            cur = self.nested_in.get(cur)
        return out

    def calls_under(self, push_ea: int) -> list[int]:
        """Calls the handler of ``push_ea`` can see: its own and those of the ``try`` nested in it."""
        return sorted(c for c, p in self.innermost.items() if p == push_ea or push_ea in self.enclosing(p))


def try_coverage(
    insns: Sequence[Insn],
    matches: Sequence[Match],
    blocks: Sequence[Block] | None = None,
    ignore_call: Callable[[Insn], bool] | None = None,
) -> TryCoverage:
    """CFG walk carrying the stack of active ``try`` pushes (like ``gcblocks.raise_targets``).

    ``TRY_PUSH`` pushes its address (the fall-through continues inside the ``try``; the handler
    block starts with the stack as it was before the push, since ``raise`` popped the record),
    ``TRY_POP`` pops. Calls met with a non-empty stack are recorded, except those for which
    ``ignore_call`` is true (runtime plumbing such as ``caml_call_gc``). A call reached with two
    different stacks keeps the first one found.
    """
    handler_of: dict[int, int] = {}
    ev: dict[int, tuple[str, int]] = {}
    for m in matches:
        if m.kind is Kind.TRY_PUSH:
            ev[m.start_ea] = ("push", m.params["handler"])
            handler_of[m.start_ea] = m.params["handler"]
        elif m.kind is Kind.TRY_POP:
            ev[m.start_ea] = ("pop", 0)
    if not handler_of or not insns:
        return TryCoverage({}, {}, {})
    if blocks is None:
        blocks = blocks_from_insns(insns, handler_of.values())
    calls = {i.ea for i in insns if i.is_call and not (ignore_call and ignore_call(i))}
    by_start = {b.start: b for b in blocks}
    starts = sorted(by_start)

    def block_of(ea: int) -> Block | None:
        import bisect

        k = bisect.bisect_right(starts, ea) - 1
        if k < 0:
            return None
        b = by_start[starts[k]]
        return b if ea < b.end else None

    inner: dict[int, int] = {}
    nested: dict[int, int | None] = {}
    seen: set[tuple[int, tuple[int, ...]]] = set()
    work: list[tuple[int, tuple[int, ...]]] = [(blocks[0].start, ())]
    max_depth = len(handler_of) + 1
    marks = sorted(set(ev) | calls)
    while work:
        start, stack = work.pop()
        if (start, stack) in seen or start not in by_start:
            continue
        seen.add((start, stack))
        b = by_start[start]
        for ea in marks:
            if ea < b.start:
                continue
            if ea >= b.end:
                break
            if ea in ev:
                what, handler = ev[ea]
                if what == "push":
                    nested.setdefault(ea, stack[-1] if stack else None)
                    hb = block_of(handler)
                    if hb is not None:
                        work.append((hb.start, stack))
                    if len(stack) < max_depth:
                        stack = (*stack, ea)
                else:
                    stack = stack[:-1]
            elif stack:
                inner.setdefault(ea, stack[-1])
        for s in b.succs:
            work.append((s, stack))
    return TryCoverage(dict(sorted(handler_of.items())), inner, nested)


# --------------------------------------------------------------------------- noreturn through a handler


def returns_via_handler(
    insns: Sequence[Insn],
    matches: Sequence[Match],
    noreturn_call: Callable[[Insn], bool],
) -> bool:
    """True when a ``ret`` of the function is reachable only by following a ``try`` handler edge.

    IDA follows code flow from the entry, stops after a call to a noreturn function, and never sees
    the edge ``try push -> handler`` (the handler address is only ever loaded with ``lea r11,
    handler``). So a function whose ``try`` body always raises (``try wrap x with E -> ...``,
    ``try failwith "x" with Failure s -> ...``) looks like it never returns and gets ``FUNC_NORET``;
    every caller then loses the code after the call. This walks the CFG from the entry the way IDA
    does (``noreturn_call(call)`` cuts the block after that call), once without and once with the
    handler as a successor of its push, and reports whether a ``ret`` is reached only in the second walk.
    """
    pushes = {m.start_ea: m.params["handler"] for m in matches if m.kind is Kind.TRY_PUSH}
    rets = [i.ea for i in insns if i.is_ret]
    if not pushes or not rets:
        return False
    blocks = blocks_from_insns(insns, pushes.values())
    by_start = {b.start: b for b in blocks}
    starts = sorted(by_start)
    cut: dict[int, int] = {}  # block start -> address of its first noreturn call
    for i in insns:
        if i.is_call and noreturn_call(i):
            k = bisect.bisect_right(starts, i.ea) - 1
            if k >= 0:
                cut.setdefault(starts[k], i.ea)

    def block_start(ea: int) -> int | None:
        k = bisect.bisect_right(starts, ea) - 1
        return starts[k] if k >= 0 and ea < by_start[starts[k]].end else None

    def reach(follow_handlers: bool) -> bool:
        """True when a ``ret`` is reached."""
        seen: set[int] = set()
        work = [blocks[0].start]
        while work:
            s = work.pop()
            if s in seen or s not in by_start:
                continue
            seen.add(s)
            b = by_start[s]
            stop = cut.get(s)
            if stop is None and any(b.start <= r < b.end for r in rets):
                return True
            if follow_handlers:
                for p, h in pushes.items():
                    if b.start <= p < b.end and (stop is None or p < stop) and (hs := block_start(h)) is not None:
                        work.append(hs)
            if stop is None:
                work.extend(b.succs)
        return False

    return not reach(False) and reach(True)
