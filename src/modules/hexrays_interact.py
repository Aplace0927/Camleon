"""Pseudocode interactions: hover hints, double-click jumps, context menu (Phase 2 / U2).

Everything that says or decides something lives in ``src.core.interact`` (pure, unit tested). This
module is the Hex-Rays / UI adapter:

* ``create_hint`` (``Hexrays_Hooks``, attached through ``src.ida.hxorder``): hover over

  - a numeric constant that can be an OCaml immediate (``7LL`` -> ``7 = Val_long(3)``),
  - ``camlX.field`` / an ``OCamlModule_X`` member -> the init-view line of that field,
  - ``APPLY(f, ..)`` / ``PARTIAL(f, ..)`` (the helper name or the closure expression) -> arity, code,
    how saturated the call is, and the frametable record of the call,
  - the callee of any call -> the frametable record (frame size, live roots, source location).

  It returns a hint only when there is something to say, otherwise 0 (IDA's default hint).
* ``double_click``: ``APPLY`` / ``PARTIAL`` (or its closure expression) jumps to the closure's code
  function when it is known; ``STR8("..")`` and the strings of a ``// match`` comment jump to the
  static string they come from when there is exactly one. Anything else returns 0 (default).
* ``populating_widget_popup`` (``UI_Hooks``): the Camleon entries of the pseudocode popup.

Every hook body is wrapped: it logs and returns the default (contract C4). ``install()`` is
idempotent and runs per database from ``views.restore_all``; ``uninstall()`` runs at plugin exit.
"""

from __future__ import annotations

from typing import Any

import ida_funcs
import ida_hexrays
import ida_idaapi
import ida_kernwin
import ida_lines
import ida_name

from src.core import abi
from src.core import interact as core
from src.core.closure import decode_closure
from src.core.errors import CamleonAnalysisError
from src.core.header import decode_header, is_plausible_static_header
from src.core.init_view import InitField, UnitInit
from src.core.mangling import SymKind, parse_symbol
from src.ida import hxorder, log
from src.ida.reader import IdaReader
from src.modules import hexrays_literal_hints as hl

HOOK_KEY = "interact"
BADADDR = ida_idaapi.BADADDR
MAX_DEPTH = 40
POPUP_ACTIONS = (
    "camleon:show_closure",
    "camleon:show_block_shape",
    "camleon:copy_as_ocaml",
    "camleon:choose_value_interpretation",
)
_MODULE_TYPE_PREFIX = "OCamlModule_"

_BIN = {
    ida_hexrays.cot_add: "+", ida_hexrays.cot_sub: "-", ida_hexrays.cot_mul: "*",
    ida_hexrays.cot_sdiv: "/", ida_hexrays.cot_udiv: "/", ida_hexrays.cot_smod: "%", ida_hexrays.cot_umod: "%",
    ida_hexrays.cot_shl: "<<", ida_hexrays.cot_sshr: ">>", ida_hexrays.cot_ushr: ">>",
    ida_hexrays.cot_band: "&", ida_hexrays.cot_bor: "|", ida_hexrays.cot_xor: "^",
    ida_hexrays.cot_eq: "==", ida_hexrays.cot_ne: "!=",
    ida_hexrays.cot_sge: ">=", ida_hexrays.cot_uge: ">=", ida_hexrays.cot_sle: "<=", ida_hexrays.cot_ule: "<=",
    ida_hexrays.cot_sgt: ">", ida_hexrays.cot_ugt: ">", ida_hexrays.cot_slt: "<", ida_hexrays.cot_ult: "<",
    ida_hexrays.cot_land: "&&", ida_hexrays.cot_lor: "||",
}  # fmt: skip
_UN = {ida_hexrays.cot_lnot: "!", ida_hexrays.cot_bnot: "~", ida_hexrays.cot_ptr: "*", ida_hexrays.cot_ref: "&"}


# --- ctree helpers --------------------------------------------------------------------------------------
def _text(e: Any) -> str:
    return ida_lines.tag_remove(e.print1(None)).strip()


def _strip(e: Any) -> Any:
    while e.op == ida_hexrays.cot_cast:
        e = e.x
    return e


def _is_helper_call(e: Any, *names: str) -> bool:
    return (e is not None and e.op == ida_hexrays.cot_call and e.x.op == ida_hexrays.cot_helper
            and (not names or e.x.helper in names))


def item_expr(item: Any) -> Any | None:
    """The expression a ``ctree_item_t`` points at (None for a statement, a label, nothing)."""
    if item is None:
        return None
    try:
        if not item.is_citem():
            return None
        it = item.it
        if it is None or not it.is_expr():
            return None
    except Exception:  # noqa: BLE001 - a fake / partial item
        return None
    e = getattr(item, "e", None)
    return e if e is not None and getattr(e, "op", None) is not None else None


def parent_expr(cfunc: Any, e: Any) -> Any | None:
    """The expression that contains ``e`` (None at the root of a statement)."""
    try:
        p = cfunc.body.find_parent_of(e)
    except Exception:  # noqa: BLE001
        return None
    return p.cexpr if p is not None and p.is_expr() else None


def _parents(cfunc: Any, e: Any) -> list[Any]:
    """Enclosing expressions of ``e``, outermost first (the shape ``hexrays_literal_hints`` expects)."""
    out: list[Any] = []
    cur = e
    for _ in range(MAX_DEPTH):
        p = parent_expr(cfunc, cur)
        if p is None:
            break
        out.append(p)
        cur = p
    out.reverse()
    return out


def to_node(cfunc: Any, e: Any, depth: int = 0) -> core.Node:
    """Convert an expression to the renderer's tree (anything unknown is kept as its pseudocode text)."""
    if depth > MAX_DEPTH:
        return core.Node("raw", _text(e))
    op = e.op
    sub = lambda x: to_node(cfunc, x, depth + 1)  # noqa: E731
    if op == ida_hexrays.cot_num:
        return core.num(int(e.numval()))
    if op == ida_hexrays.cot_neg:
        x = e.x
        while x.op == ida_hexrays.cot_cast:
            x = x.x
        if x.op == ida_hexrays.cot_num:
            return core.num(-int(x.numval()))
        return core.Node("un", "-", (sub(e.x),))
    if op == ida_hexrays.cot_str:
        return core.Node("str", str(e.string))
    if op == ida_hexrays.cot_obj:
        return core.name(ida_name.get_name(e.obj_ea) or _text(e))
    if op == ida_hexrays.cot_var:
        lvars = cfunc.get_lvars()
        return core.name(lvars[e.v.idx].name if 0 <= e.v.idx < len(lvars) else _text(e))
    if op == ida_hexrays.cot_helper:
        return core.name(str(e.helper))
    if op == ida_hexrays.cot_cast:
        return core.Node("cast", "", (sub(e.x),))
    if op in _UN:
        return core.Node("un", _UN[op], (sub(e.x),))
    if op in _BIN:
        return core.Node("bin", _BIN[op], (sub(e.x), sub(e.y)))
    if op in (ida_hexrays.cot_memref, ida_hexrays.cot_memptr):
        field = _text(e).rsplit(".", 1)[-1].rsplit("->", 1)[-1]
        return core.Node("member", field, (sub(e.x),))
    if op == ida_hexrays.cot_idx:
        return core.call("Field", sub(e.x), sub(e.y))
    if op == ida_hexrays.cot_asg:
        return core.Node("assign", "=", (sub(e.x), sub(e.y)))
    if op == ida_hexrays.cot_call:
        args = tuple(sub(e.a[i]) for i in range(e.a.size()))
        callee = e.x
        if callee.op == ida_hexrays.cot_helper:
            return core.Node("call", str(callee.helper), args)
        if callee.op == ida_hexrays.cot_obj:
            return core.Node("call", ida_name.get_name(callee.obj_ea) or _text(callee), args)
        return core.Node("call", _text(callee), args)
    return core.Node("raw", _text(e))


# --- what is under the cursor ---------------------------------------------------------------------------
def module_field(expr: Any) -> tuple[UnitInit, InitField] | None:
    """The init-view field a ``camlX.field`` / ``OCamlModule_X`` member access reads (None: not one)."""
    if expr is None or expr.op not in (ida_hexrays.cot_memref, ida_hexrays.cot_memptr):
        return None
    unit = ""
    base = _strip(expr.x)
    if base.op == ida_hexrays.cot_obj:
        sym = parse_symbol(ida_name.get_name(base.obj_ea) or "")
        if sym.kind is SymKind.MODULE_BLOCK and sym.unit:
            unit = sym.unit
    if not unit:
        tname = base.type.get_pointed_object().dstr() if base.type.is_ptr() else base.type.dstr()
        tname = tname.replace("struct ", "").strip()
        if tname.startswith(_MODULE_TYPE_PREFIX):
            unit = tname[len(_MODULE_TYPE_PREFIX):]
    if not unit:
        return None
    from src.modules import init_view

    ui = init_view.unit_init(unit)
    if ui is None:
        return None
    index = int(expr.m) // abi.WORD_SIZE
    field = next((f for f in ui.fields if f.index == index), None)
    return (ui, field) if field is not None else None


def closure_call_of(cfunc: Any, e: Any) -> tuple[Any, str] | None:
    """The ``APPLY`` / ``PARTIAL`` call that ``e`` is the helper name or the closure expression of."""
    cur = e
    if _is_helper_call(e, "APPLY", "PARTIAL"):
        return e, str(e.x.helper)
    p = parent_expr(cfunc, e)
    if _is_helper_call(p, "APPLY", "PARTIAL") and p.x.obj_id == e.obj_id:
        return p, str(p.x.helper)
    for _ in range(8):
        p = parent_expr(cfunc, cur)
        if p is None:
            return None
        if _is_helper_call(p, "APPLY", "PARTIAL"):
            if p.a.size() > 0 and p.a[0].obj_id == cur.obj_id:
                return p, str(p.x.helper)
            return None
        through_field = _is_helper_call(p, "Field") and p.a.size() > 0 and p.a[0].obj_id == cur.obj_id
        if p.op in (ida_hexrays.cot_cast, ida_hexrays.cot_ref, ida_hexrays.cot_ptr, ida_hexrays.cot_memref,
                    ida_hexrays.cot_memptr, ida_hexrays.cot_idx) or through_field:
            cur = p
            continue
        return None
    return None


def callee_call_of(cfunc: Any, e: Any) -> Any | None:
    """The call whose callee token ``e`` is (``camlA_f(..)``, the ``APPLY`` helper...)."""
    p = parent_expr(cfunc, e)
    return p if p is not None and p.op == ida_hexrays.cot_call and p.x.obj_id == e.obj_id else None


class Target:
    """What a closure expression is known to be: the code it runs and what the closure block says."""

    __slots__ = ("code", "arity", "has_env")

    def __init__(self, code: int | None, arity: int | None, has_env: bool | None) -> None:
        self.code, self.arity, self.has_env = code, arity, has_env


def closure_target(cfunc: Any, call: Any) -> Target:
    """Resolve the closure of an ``APPLY`` / ``PARTIAL`` call statically (every field may stay None)."""
    code: int | None = None
    arity: int | None = None
    has_env: bool | None = None
    first_ref = _strip(call.a[0]) if call.a.size() else None
    if first_ref is not None and first_ref.op == ida_hexrays.cot_ref:
        first_ref = _strip(first_ref.x)
    if call.x.helper == "APPLY":
        try:
            from src.modules import envfields

            code = envfields.call_targets(cfunc.entry_ea).get(call.ea)
        except Exception as exc:  # noqa: BLE001 - the flow analysis is best effort
            log.debug(f"interact: closure targets of 0x{cfunc.entry_ea:X}: {type(exc).__name__}: {exc}")
    if first_ref is not None and first_ref.op == ida_hexrays.cot_obj:
        ea = first_ref.obj_ea
        f = ida_funcs.get_func(ea)
        if f is not None and f.start_ea == ea:
            code = code or ea
        else:
            try:
                blk = decode_closure(IdaReader(), ea)
                code = code or blk.funcs[0].code
                arity, has_env = blk.funcs[0].closinfo.arity, bool(blk.env)
            except (CamleonAnalysisError, ValueError):
                pass
    elif first_ref is not None:
        got = module_field(first_ref)
        if got is not None and got[1].kind == "closure" and got[1].target is not None:
            code = code or got[1].target
    if code is not None and arity is None:
        from src.modules import closure as closure_mod

        entry = closure_mod.closure_info(code)
        if entry is not None:
            arity, has_env = entry.arity, entry.has_env
    return Target(code, arity, has_env)


def closure_lines(cfunc: Any, call: Any, kind: str) -> list[str]:
    t = closure_target(cfunc, call)
    return core.closure_hint(
        kind, nargs=max(call.a.size() - 1, 0), target_name=ida_name.get_name(t.code) if t.code is not None else None,
        target_ea=t.code, arity=t.arity, has_env=t.has_env,
    )


def frame_lines(call: Any) -> list[str]:
    """Frametable record of the call (empty when none was built or the call has no known address)."""
    ea = call.ea
    if ea == BADADDR:
        return []
    from src.modules import frametable

    ret = frametable.retaddr_of_call(ea)
    d = frametable.descr_at(ret) if ret is not None else None
    return core.frame_hint(d) if d is not None else []


_RAW_RESULT_HELPERS = ("Long_val", "Wosize_val", "Tag_val", "Double_val", "Int32_val", "Int64_val")
_COMPARE = frozenset({
    ida_hexrays.cot_eq, ida_hexrays.cot_ne, ida_hexrays.cot_sge, ida_hexrays.cot_uge, ida_hexrays.cot_sle,
    ida_hexrays.cot_ule, ida_hexrays.cot_sgt, ida_hexrays.cot_ugt, ida_hexrays.cot_slt, ida_hexrays.cot_ult,
})


def _compared_with_raw(cfunc: Any, node: Any) -> bool:
    """``Long_val(a0) == 5``: the 5 is compared with a decoded number, it is not an OCaml word."""
    p = parent_expr(cfunc, node)
    if p is None or p.op not in _COMPARE:
        return False
    other = p.y if p.x.obj_id == node.obj_id else p.x
    return _is_helper_call(_strip(other), *_RAW_RESULT_HELPERS)


def number_lines(cfunc: Any, e: Any) -> list[str]:
    """The immediate a numeric constant can be (the constant, or the ``Val_long(k)`` around its token)."""
    node = e
    p = parent_expr(cfunc, e)
    if p is not None and ((_is_helper_call(p, "Val_long") and (p.x.obj_id == e.obj_id or p.a[0].obj_id == e.obj_id))
                          or (p.op == ida_hexrays.cot_neg and p.x.obj_id == e.obj_id)):
        node = p
    lit = hl._literal(node)
    if lit is None or not hl._safe(node, _parents(cfunc, node)) or _compared_with_raw(cfunc, node):
        return []
    text = core.number_hint(lit[1])
    return [text] if text else []


def hint_lines(cfunc: Any, e: Any) -> list[str]:
    """The hover text for the expression ``e`` of ``cfunc`` (empty: nothing to say)."""
    if e.op in (ida_hexrays.cot_num, ida_hexrays.cot_neg, ida_hexrays.cot_call, ida_hexrays.cot_helper):
        lines = number_lines(cfunc, e)
        if lines:
            return lines
    got = module_field(e)
    if got is not None:
        return core.field_hint(*got)
    cc = closure_call_of(cfunc, e)
    if cc is not None:
        return closure_lines(cfunc, cc[0], cc[1]) + frame_lines(cc[0])
    call = callee_call_of(cfunc, e)
    if call is not None:
        return frame_lines(call)
    return []


# --- jumps ----------------------------------------------------------------------------------------------
_strings_cache: tuple[tuple[str, int], list[tuple[int, bytes]]] | None = None


def static_strings() -> list[tuple[int, bytes]]:
    """``(address, content)`` of the static strings of the user units (header scan, cached per database)."""
    global _strings_cache
    import ida_loader
    import ida_nalt

    key = (ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "", ida_nalt.get_imagebase())
    if _strings_cache is not None and _strings_cache[0] == key:
        return _strings_cache[1]
    from src.core.scan import scan_static_blocks
    from src.modules import mlstring, program, symbol

    reader = IdaReader()
    profile = symbol.detect_idb_profile()
    ranges = symbol.ida_pointer_ranges()
    out: list[tuple[int, bytes]] = []
    for u in program.get_program_model().user_units():
        lo, hi = u.data
        if hi <= lo:
            continue
        for cand in scan_static_blocks(reader, lo, hi, profile, pointer_ranges=ranges):
            if cand.tag != abi.Tag.STRING:
                continue
            try:
                out.append((cand.ea, mlstring.analyze_string(reader, cand.ea).content))
            except CamleonAnalysisError:
                continue
    _strings_cache = (key, out)
    return out


def forget_strings() -> None:
    global _strings_cache
    _strings_cache = None


def string_target(chunk: bytes, only: list[bytes] | None) -> list[int]:
    """Static strings that the word ``chunk`` (or the whole string, with ``only``) can come from."""
    return core.string_candidates(static_strings(), chunk, only)


def _whole_string_target(data: bytes) -> list[int]:
    return [ea for ea, content in static_strings() if content == data]


def _function_lines(cfunc: Any) -> list[str]:
    return [ida_lines.tag_remove(ln.line) for ln in cfunc.get_pseudocode()]


def _str8_chunk(cfunc: Any, e: Any) -> bytes | None:
    """The bytes of the ``STR8("..")`` call that ``e`` is (the call, its helper name or its literal)."""
    call = e if _is_helper_call(e, "STR8") else None
    if call is None:
        p = parent_expr(cfunc, e)
        if _is_helper_call(p, "STR8"):
            call = p
    if call is None or call.a.size() != 1 or call.a[0].op != ida_hexrays.cot_str:
        return None
    return core.chunk_bytes(str(call.a[0].string))


def jump_target(cfunc: Any, e: Any | None, line: str | None = None, col: int = 0) -> tuple[int, str] | None:
    """Where a double click goes: ``(address, what)`` or None (leave IDA's behaviour alone)."""
    if e is not None:
        cc = closure_call_of(cfunc, e)
        if cc is not None:
            code = closure_target(cfunc, cc[0]).code
            if code is not None:
                return code, f"{cc[1]} code"
        chunk = _str8_chunk(cfunc, e)
        if chunk:
            full = core.match_comment_strings(_function_lines(cfunc))
            found = string_target(chunk, full or None) if full else []
            if not found:
                found = string_target(chunk, None)
            if len(found) == 1:
                return found[0], "static string"
            if found:
                log.info("string word matches " + ", ".join(log.fmt_ea(a) for a in found[:6]) + ": ambiguous, no jump")
            return None
    if line is not None and line.lstrip().startswith("//"):
        data = core.literal_at(line, col)
        if data:
            found = _whole_string_target(data)
            if len(found) == 1:
                return found[0], "static string"
    return None


def static_block_of(expr: Any) -> int | None:
    """Address of the static block the expression names (``&camlX_12``, a module field's value, ``Field(b, i)``'s block)."""
    cur = _strip(expr)
    for _ in range(6):
        if cur.op in (ida_hexrays.cot_ref, ida_hexrays.cot_ptr):
            cur = _strip(cur.x)
        elif _is_helper_call(cur, "Field") and cur.a.size():
            cur = _strip(cur.a[0])
        else:
            break
    ea: int | None = None
    if cur.op == ida_hexrays.cot_obj:
        ea = cur.obj_ea
    else:
        got = module_field(cur)
        if got is not None and got[1].value is not None:
            ea = got[1].value
    return ea if ea is not None and _has_static_header(ea) else None


def _has_static_header(ea: int) -> bool:
    try:
        return is_plausible_static_header(decode_header(IdaReader().word(ea - abi.WORD_SIZE)))
    except (CamleonAnalysisError, ValueError):
        return False


def block_shape_lines(ea: int) -> list[str]:
    from src.core.staticval import render_static

    reader = IdaReader()
    word = reader.word(ea - abi.WORD_SIZE)
    try:
        text = render_static(reader, ea)
    except Exception as exc:  # noqa: BLE001
        log.debug(f"interact: static value at {log.fmt_ea(ea)}: {type(exc).__name__}: {exc}")
        text = None
    return core.block_shape(ea, word, decode_header(word), text, ida_name.get_name(ea) or "")


# --- the hooks ------------------------------------------------------------------------------------------
class _InteractHooks(ida_hexrays.Hexrays_Hooks):
    def create_hint(self, vu: Any) -> Any:
        try:
            vu.get_current_item(ida_hexrays.USE_MOUSE)
            e = item_expr(vu.item)
            if e is None or vu.cfunc is None:
                return 0
            payload = core.hint_payload(hint_lines(vu.cfunc, e))
            return (1, payload[0], payload[1]) if payload is not None else 0
        except Exception as exc:  # noqa: BLE001 - never raise into Hex-Rays
            log.error(f"hint: {type(exc).__name__}: {exc}")
            return 0

    def double_click(self, vu: Any, shift_state: int) -> int:
        try:
            if vu.cfunc is None:
                return 0
            vu.get_current_item(ida_hexrays.USE_KEYBOARD)
            e = item_expr(vu.item)
            line = col = None
            try:
                lines = vu.cfunc.get_pseudocode()
                line = ida_lines.tag_remove(lines[vu.cpos.lnnum].line)
                col = int(vu.cpos.x)
            except Exception:  # noqa: BLE001 - no cursor position (fake vdui)
                pass
            found = jump_target(vu.cfunc, e, line, col or 0)
            if found is None:
                return 0
            return 1 if ida_kernwin.jumpto(found[0]) else 0
        except Exception as exc:  # noqa: BLE001
            log.error(f"double click: {type(exc).__name__}: {exc}")
            return 0


class _PopupHooks(ida_kernwin.UI_Hooks):
    def populating_widget_popup(self, widget: Any, popup_handle: Any, ctx: Any = None) -> None:
        try:
            if ida_kernwin.get_widget_type(widget) != ida_kernwin.BWN_PSEUDOCODE:
                return
            for name in POPUP_ACTIONS:
                ida_kernwin.attach_action_to_popup(widget, popup_handle, name, None)
        except Exception as exc:  # noqa: BLE001
            log.error(f"popup: {type(exc).__name__}: {exc}")


_hooks: _InteractHooks | None = None
_popup: _PopupHooks | None = None


def is_installed() -> bool:
    return _hooks is not None


def install() -> bool:
    """Hook hints, double clicks and the popup (idempotent)."""
    global _hooks, _popup
    if _hooks is not None:
        return True
    if not ida_hexrays.init_hexrays_plugin():
        return False
    _hooks = _InteractHooks()
    if not hxorder.attach(HOOK_KEY, _hooks):
        _hooks = None
        return False
    _popup = _PopupHooks()
    _popup.hook()
    return True


def uninstall() -> None:
    global _hooks, _popup
    if _hooks is not None:
        hxorder.detach(HOOK_KEY)
        _hooks = None
    if _popup is not None:
        _popup.unhook()
        _popup = None
    forget_strings()


def restore() -> None:
    """Per-database start-up entry (``views.restore_all``): there is nothing stored, just hook."""
    install()


# --- actions --------------------------------------------------------------------------------------------
def _current() -> tuple[Any, Any, Any | None] | None:
    """``(vdui, cfunc, expression under the cursor)`` of the current pseudocode window."""
    from src.modules import value_hints

    vdui = value_hints._current_vdui()
    if vdui is None:
        log.info("open the function in pseudocode first")
        return None
    vdui.get_current_item(ida_hexrays.USE_KEYBOARD)
    return vdui, vdui.cfunc, item_expr(vdui.item)


def show_closure_for(cfunc: Any, e: Any | None, jump: bool = True) -> list[str] | None:
    """*Show closure* on the expression ``e``: jump to the code, return the text it printed (None: no closure)."""
    cc = closure_call_of(cfunc, e) if e is not None else None
    if cc is None and e is not None and e.op in (ida_hexrays.cot_obj, ida_hexrays.cot_memref, ida_hexrays.cot_memptr):
        # the closure value itself (a static closure block, a module field): look at it as ``APPLY(e)``
        got = module_field(e)
        ea = _strip(e).obj_ea if e.op == ida_hexrays.cot_obj else None
        code = got[1].target if got is not None and got[1].kind == "closure" else None
        lines = []
        if ea is not None:
            try:
                blk = decode_closure(IdaReader(), ea)
                code = blk.funcs[0].code
                lines = core.closure_hint("closure", nargs=0, target_name=ida_name.get_name(code), target_ea=code,
                                          arity=blk.funcs[0].closinfo.arity, has_env=bool(blk.env))
                lines[0] = f"closure block {log.fmt_ea(ea)}: env words {len(blk.env)}"
            except (CamleonAnalysisError, ValueError):
                pass
        if code is None:
            return None
        lines = lines or core.field_hint(*got)
        if jump:
            ida_kernwin.jumpto(code)
        return lines
    if cc is None:
        return None
    t = closure_target(cfunc, cc[0])
    lines = closure_lines(cfunc, cc[0], cc[1])
    if t.code is None:
        return lines
    if jump:
        ida_kernwin.jumpto(t.code)
    return lines


def show_closure() -> None:
    """Action *Camleon: Show closure*: jump to the closure's code, print its arity / environment."""
    try:
        cur = _current()
        if cur is None:
            return
        _, cfunc, e = cur
        lines = show_closure_for(cfunc, e)
        if lines is None:
            log.info("no closure under the cursor: put it on APPLY / PARTIAL, a closure variable or camlX.field")
            return
        log.info("\n".join(lines))
    except Exception as exc:  # noqa: BLE001 - action boundary
        log.error(f"show closure: {type(exc).__name__}: {exc}")


def block_shape_for(cfunc: Any, e: Any | None) -> list[str] | None:
    ea = static_block_of(e) if e is not None else None
    return block_shape_lines(ea) if ea is not None else None


def show_block_shape() -> None:
    """Action *Camleon: Show block shape*: header, tag, size and the static value of the block under the cursor."""
    try:
        cur = _current()
        if cur is None:
            return
        _, cfunc, e = cur
        lines = block_shape_for(cfunc, e)
        if lines is None:
            log.info("no static block under the cursor: put it on &camlX_N, camlX.field or Field(..)")
            return
        log.info("\n".join(lines))
    except Exception as exc:  # noqa: BLE001
        log.error(f"show block shape: {type(exc).__name__}: {exc}")


def ocaml_text(cfunc: Any, item: Any) -> str | None:
    """OCaml-like text of the selected expression, or of the expression of the selected statement."""
    e = item_expr(item)
    if e is None and item is not None:
        try:
            ins = item.it.cinsn if item.is_citem() and not item.it.is_expr() else None
        except Exception:  # noqa: BLE001
            ins = None
        if ins is not None and ins.op == ida_hexrays.cit_return:
            e = ins.creturn.expr
        elif ins is not None and ins.op == ida_hexrays.cit_expr:
            e = ins.cexpr
    return core.to_ocaml(to_node(cfunc, e)) if e is not None else None


def copy_text(text: str) -> bool:
    """Put ``text`` on the clipboard through whichever Qt binding IDA ships (False: no GUI)."""
    try:
        try:
            from PyQt5 import QtWidgets
        except ImportError:
            from PySide6 import QtWidgets
        app = QtWidgets.QApplication.instance()
        if app is None:
            return False
        app.clipboard().setText(text)
        return True
    except Exception as exc:  # noqa: BLE001
        log.debug(f"interact: clipboard: {type(exc).__name__}: {exc}")
        return False


def copy_as_ocaml() -> None:
    """Action *Camleon: Copy as OCaml*: the selected expression, OCaml-like, on the clipboard (and in Output)."""
    try:
        cur = _current()
        if cur is None:
            return
        vdui, cfunc, _ = cur
        text = ocaml_text(cfunc, vdui.item)
        if not text:
            log.info("select an expression in pseudocode first")
            return
        copied = copy_text(text)
        log.info(("copied: " if copied else "no clipboard, text: ") + text)
    except Exception as exc:  # noqa: BLE001
        log.error(f"copy as OCaml: {type(exc).__name__}: {exc}")
