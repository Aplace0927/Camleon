"""Apply the object model to the IDB: struct per shape, header word, names, drefs (WP1.2/1.4).

Analysis lives in ``src.core.objects`` (pure). This module is the only place that mutates the
IDB (contract C3). Dispatch is a registry keyed by tag: :data:`APPLIERS`. Closures and strings
keep their dedicated paths (``closure.identify_closure`` / ``mlstring.identify_string``);
everything else is classified by the core and applied here.

Typing per shape (contract C5, the name encodes every shape parameter):

* tags 0..243, Lazy/Forward/Object/Cont: ``OCamlBlock_t<tag>_w<wosize>`` = ``wosize`` x ``value``
  (an array ``value items[N]`` above :data:`MAX_STRUCT_FIELDS`)
* Double: ``OCamlDouble``; Double_array: ``double[n]``; Abstract: ``unsigned char[n]``
* Custom: ``OCamlCustom_w<wosize>`` = ``void *ops`` + payload words

Naming (C6): the object keeps any existing name; an unnamed object becomes
``OCamlBlock_t<tag>_<EA>``; the header word is typed ``OCamlBlockHeader`` and named
``HDR__<name>``. Fields that hold a pointer into a loaded segment get a data xref; tagged-int
fields are summarised in a comment at the object head.

Ref: ABI doc section 3 (tags), roadmap WP1.2/WP1.4.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import ida_bytes
import ida_nalt
import ida_segment
import ida_typeinf
import ida_xref
import idautils

from src.core import abi, objects, staticval
from src.core.errors import NotAnObject
from src.core.header import read_header
from src.core.objects import FieldKind, BlockModel
from src.core.report import ApplyReport
from src.ida import log, naming, types
from src.ida.reader import IdaReader
from src.modules import closure, mlstring, mltypes, mlvalue

BLOCK_PREFIX = "OCamlBlock_"
CUSTOM_PREFIX = "OCamlCustom_w"
COMMENT_PREFIX = "OCaml "
# WP1.5 writes this on module blocks (contents are only known after .entry runs); the generic
# block summary below must not overwrite it with the static image's placeholder fields.
MODULE_COMMENT_PREFIX = "OCaml module "
# Above this many fields a block struct uses one ``value items[N]`` array member.
MAX_STRUCT_FIELDS = 32
_MAX_COMMENT_ITEMS = 8
# Types we write ourselves: anything else already at the address (WP1.5 module structs,
# user types) is left alone.
# (IDA also propagates the bare ``value`` typedef onto module-block symbols.)
_OWN_TYPE_PREFIXES = (
    BLOCK_PREFIX, CUSTOM_PREFIX, mltypes.DOUBLE_TYPE, "double", "unsigned char", "unsigned __int8",
    "value",
)

Ranges = Sequence[tuple[int, int]] | None


def ida_pointer_ranges() -> list[tuple[int, int]]:
    """``(start, end)`` of every loaded segment: where OCaml data/code pointers may point."""
    out = []
    for seg_ea in idautils.Segments():
        seg = ida_segment.getseg(seg_ea)
        if seg is not None:
            out.append((seg.start_ea, seg.end_ea))
    return out


# ---------------------------------------------------------------------------
# Shapes (pure string builders: no IDB access)
# ---------------------------------------------------------------------------


def block_struct_name(tag: int, wosize: int) -> str:
    return f"{BLOCK_PREFIX}t{tag}_w{wosize}"


def block_struct_fields(wosize: int) -> list[str]:
    if wosize > MAX_STRUCT_FIELDS:
        return [f"value items[{wosize}]"]
    return [f"value f{i}" for i in range(wosize)]


def custom_struct_name(wosize: int) -> str:
    return f"{CUSTOM_PREFIX}{wosize}"


def custom_struct_fields(wosize: int) -> list[str]:
    n = wosize - 1
    return ["void *ops", "unsigned __int64 data" + (f"[{n}]" if n > 1 else "")]


# ---------------------------------------------------------------------------
# IDB helpers
# ---------------------------------------------------------------------------


def _existing_type(ea: int) -> str:
    tif = ida_typeinf.tinfo_t()
    return str(tif) if ida_nalt.get_tinfo(tif, ea) else ""


def _type_ok(ea: int, wanted: str, apply: Callable[[], bool]) -> bool:
    """Apply a type unless the item already has it or carries a foreign (non-Camleon) type."""
    have = _existing_type(ea)
    if have == wanted:
        return True
    if have and not have.startswith(_OWN_TYPE_PREFIXES):
        log.debug(f"keep existing type '{have}' at {log.fmt_ea(ea)}")
        return True
    return apply()


def _apply_struct(ea: int, name: str, fields: list[str]) -> bool:
    return types.ensure_struct(name, fields) and _type_ok(
        ea, name, lambda: types.apply_named_type(ea, name)
    )


def _apply_decl(ea: int, decl: str) -> bool:
    return _type_ok(ea, decl, lambda: types.apply_decl(ea, decl))


def _set_comment(ea: int, text: str) -> None:
    """Repeatable comment; never replaces one that is not ours."""
    old = ida_bytes.get_cmt(ea, True) or ""
    if old and (not old.startswith(COMMENT_PREFIX) or old.startswith(MODULE_COMMENT_PREFIX)):
        return
    if old != text:
        ida_bytes.set_cmt(ea, text, True)


def _add_field_drefs(obj: BlockModel, words: Sequence[int], ranges: Ranges) -> None:
    """Data xref ``obj -> pointee`` for every pointer field.

    IDA refuses xrefs whose source is a tail byte (``add_dref`` returns False for the 2nd+
    member of a struct item), so all of them hang off the object's head address.
    """
    ws = abi.WORD_SIZE
    for w in dict.fromkeys(words):
        if objects.field_kind(w, ranges, ws) is FieldKind.POINTER:
            ida_xref.add_dref(obj.ea, w, ida_xref.dr_O)


def _int_summary(words: Sequence[int]) -> str:
    ws = abi.WORD_SIZE
    ints = [f"f{i} = {objects.untag(w, ws)}" for i, w in enumerate(words) if w & 1]
    if len(ints) > _MAX_COMMENT_ITEMS:
        ints = ints[:_MAX_COMMENT_ITEMS] + ["..."]
    return ", ".join(ints)


def _value_text(ea: int) -> str:
    """The static value at ``ea`` as OCaml-like text (S9: ``[1; 2; 3]``, ``("a", 2)``), "" when unreadable."""
    try:
        return staticval.render_static(IdaReader(), ea) or ""
    except Exception as exc:  # noqa: BLE001 - a comment must never fail the scan
        log.debug(f"static value at {log.fmt_ea(ea)}: {type(exc).__name__}: {exc}")
        return ""


def _finish(obj: BlockModel, comment: str, problems: list[str], report: ApplyReport) -> None:
    """Name + header typing (shared tail of every non-delegated apply) and report."""
    name = mlvalue.block_name(obj.ea)
    if not name:
        name = f"{BLOCK_PREFIX}t{obj.tag}_{obj.ea:X}"
        naming.safe_set_name(obj.ea, name)
        name = mlvalue.block_name(obj.ea) or name
    if not mlvalue.apply_block_header(obj.ea, name):
        problems.append("header type")
    _set_comment(obj.ea, comment)
    if problems:
        report.add_failure(obj.ea, "; ".join(problems))
    else:
        report.add_ok()


# ---------------------------------------------------------------------------
# Per-kind apply (classified objects)
# ---------------------------------------------------------------------------

Apply = Callable[[BlockModel, Ranges, ApplyReport], None]
_BY_TYPE: dict[type, Apply] = {}


def _kind(*classes: type) -> Callable[[Apply], Apply]:
    def deco(fn: Apply) -> Apply:
        for c in classes:
            _BY_TYPE[c] = fn
        return fn

    return deco


def _apply_words(
    obj: BlockModel, words: Sequence[int], label: str, ranges: Ranges, report: ApplyReport
) -> None:
    problems: list[str] = []
    sname = block_struct_name(obj.tag, obj.wosize)
    if not _apply_struct(obj.ea, sname, block_struct_fields(obj.wosize)):
        problems.append(f"struct {sname}")
    _add_field_drefs(obj, words, ranges)
    note = f"OCaml {label}, tag {obj.tag}, {obj.wosize} field{'s' * (obj.wosize != 1)}"
    value = _value_text(obj.ea)  # S9: the whole value first, the per-word ints summary as before
    ints = _int_summary(words)
    _finish(obj, note + (f" = {value}" if value else "") + (f"; ints: {ints}" if ints else ""), problems, report)


@_kind(objects.Block)
def _apply_block(obj: objects.Block, ranges: Ranges, report: ApplyReport) -> None:
    _apply_words(obj, obj.fields, "block", ranges, report)


@_kind(objects.ObjectBlock)
def _apply_oobject(obj: objects.ObjectBlock, ranges: Ranges, report: ApplyReport) -> None:
    _apply_words(obj, obj.fields, "object/exception", ranges, report)


@_kind(objects.Lazy)
def _apply_lazy(obj: objects.Lazy, ranges: Ranges, report: ApplyReport) -> None:
    _apply_words(obj, (obj.field,), "forcing lazy" if obj.forcing else "lazy", ranges, report)


@_kind(objects.Forward)
def _apply_forward(obj: objects.Forward, ranges: Ranges, report: ApplyReport) -> None:
    _apply_words(obj, (obj.target,), "forward", ranges, report)


@_kind(objects.Double)
def _apply_double(obj: objects.Double, ranges: Ranges, report: ApplyReport) -> None:
    problems = [] if _type_ok(
        obj.ea, mltypes.DOUBLE_TYPE, lambda: types.apply_named_type(obj.ea, mltypes.DOUBLE_TYPE)
    ) else ["double type"]
    _finish(obj, f"OCaml float {obj.value!r}", problems, report)


@_kind(objects.DoubleArray)
def _apply_double_array(obj: objects.DoubleArray, ranges: Ranges, report: ApplyReport) -> None:
    problems = [] if _apply_decl(obj.ea, f"double [{len(obj.values)}]") else ["double array type"]
    shown = ", ".join(repr(v) for v in obj.values[:_MAX_COMMENT_ITEMS])
    more = ", ..." if len(obj.values) > _MAX_COMMENT_ITEMS else ""
    value = _value_text(obj.ea)  # S9: [|1.; 2.; 3.5|]
    _finish(obj, f"OCaml float array/record {f'= {value}' if value else f'[{shown}{more}]'}", problems, report)


@_kind(objects.Custom)
def _apply_custom(obj: objects.Custom, ranges: Ranges, report: ApplyReport) -> None:
    problems: list[str] = []
    sname = custom_struct_name(obj.wosize)
    if not _apply_struct(obj.ea, sname, custom_struct_fields(obj.wosize)):
        problems.append(f"struct {sname}")
    ida_xref.add_dref(obj.ea, obj.ops_ea, ida_xref.dr_O)
    note = f"OCaml custom block, ops {obj.ops_name or f'0x{obj.ops_ea:X}'}"
    if obj.kind in ("int32", "int64", "nativeint"):
        note += f" ({obj.kind} {obj.int_value})"
        if value := _value_text(obj.ea):
            note += f" = {value}"
    _finish(obj, note, problems, report)


@_kind(objects.Abstract)
def _apply_abstract(obj: objects.Abstract, ranges: Ranges, report: ApplyReport) -> None:
    problems = [] if _apply_decl(obj.ea, f"unsigned char [{len(obj.data)}]") else ["abstract type"]
    _finish(obj, f"OCaml abstract block, {len(obj.data)} bytes", problems, report)


def apply_object(obj: BlockModel, ranges: Ranges = None, report: ApplyReport | None = None) -> ApplyReport:
    """Apply a classified object (everything except closures/strings, which delegate)."""
    report = report if report is not None else ApplyReport()
    fn = _BY_TYPE.get(type(obj))
    if fn is None:
        report.add_skip(f"tag {obj.tag}")
    else:
        fn(obj, ranges, report)
    return report


# ---------------------------------------------------------------------------
# Tag registry (address-level entry points)
# ---------------------------------------------------------------------------

Applier = Callable[[int, abi.Profile, ApplyReport, Ranges], None]
APPLIERS: dict[int, Applier] = {}


def register_applier(*tags: int) -> Callable[[Applier], Applier]:
    def deco(fn: Applier) -> Applier:
        for t in tags:
            APPLIERS[int(t)] = fn
        return fn

    return deco


@register_applier(abi.Tag.CLOSURE)
def _closure_applier(ea: int, profile: abi.Profile, report: ApplyReport, ranges: Ranges) -> None:
    closure.identify_closure(ea, profile, report)


@register_applier(abi.Tag.STRING)
def _string_applier(ea: int, profile: abi.Profile, report: ApplyReport, ranges: Ranges) -> None:
    mlstring.identify_string(ea, report)


@register_applier(abi.Tag.INFIX)
def _infix_applier(ea: int, profile: abi.Profile, report: ApplyReport, ranges: Ranges) -> None:
    report.add_skip("tag 249 (infix, typed with its closure)")


def _generic_applier(ea: int, profile: abi.Profile, report: ApplyReport, ranges: Ranges) -> None:
    try:
        obj = objects.analyze_object(IdaReader(), ea, profile, pointer_ranges=ranges)
    except NotAnObject as exc:
        log.debug(str(exc))
        report.add_skip("not an object (null custom ops)")
        return
    except ValueError as exc:
        report.add_failure(ea, str(exc))
        return
    apply_object(obj, ranges, report)


def applier_for(tag: int) -> Applier:
    """Registered applier for ``tag``; the generic classify-then-apply path otherwise."""
    return APPLIERS.get(tag, _generic_applier)


def identify_object(
    ea: int,
    profile: abi.Profile = abi.DEFAULT_PROFILE,
    report: ApplyReport | None = None,
    *,
    tag: int | None = None,
    pointer_ranges: Ranges = None,
) -> ApplyReport:
    """Classify the object at ``ea`` (first field) and type/name it. Errors go to the report.

    ``tag`` may be passed when the caller already knows it (header scan); otherwise it is read
    from the header word. ``pointer_ranges`` defaults to the loaded segments.
    """
    report = report if report is not None else ApplyReport()
    if pointer_ranges is None:
        pointer_ranges = ida_pointer_ranges()
    try:
        if tag is None:
            tag = read_header(IdaReader(), ea).tag
        applier_for(tag)(ea, profile, report, pointer_ranges)
    except Exception as exc:  # noqa: BLE001 - one bad object must not abort a scan (C8)
        report.add_failure(ea, f"{type(exc).__name__}: {exc}")
    return report


__all__ = [
    "APPLIERS",
    "apply_object",
    "applier_for",
    "block_struct_fields",
    "block_struct_name",
    "custom_struct_fields",
    "custom_struct_name",
    "ida_pointer_ranges",
    "identify_object",
    "register_applier",
]
