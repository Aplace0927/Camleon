"""OCaml type propagation in Hex-Rays pseudocode (WP2.6, first version).

Hex-Rays prints OCaml values as ``__int64`` / ``_QWORD *`` and closure fields as
``*(_QWORD *)(env + 16)``. Using facts Camleon already has, this pass gives locals OCaml types:

1. **GC roots -> ``value``**: a stack variable whose slot is a live root at some call site of the
   function's frametable (WP4.5) is an OCaml value and is typed ``value`` when Hex-Rays gave it
   only an integer/pointer type. Needs the frametable index (built by Identify All Units).
2. **Closure environments**: the ``env`` parameter of a function that belongs to a closure block
   (WP1.6 closure map; static blocks and run-time allocations) is typed with the struct of that
   block, ``OCamlClosure_a<arity>_w<wosize>`` for single functions (the very struct of the static
   closures), so ``*(_QWORD *)(env + 16)`` reads ``env->env0``. Functions inside a closure set get
   the tail of the set, ``OCamlClosureSet_w<w>_<sig>_f<k>``. Structs are created on demand, never
   replacing an existing type.
3. **Closure callees**: variables applied with ``APPLY`` / ``caml_applyN`` / ``(*f)(x, f)`` are
   closures and are typed ``OCamlClosure *`` (``OCamlClosure { value code; value closinfo; }``).
   This needs the ctree, so it runs at ``CMAT_FINAL``; it understands the call both before and
   after ``hexrays_closure`` rewrote it.

Mechanism (the lesson of WP2.3 / GUI test #3): Hex-Rays hooks only, **nothing is persisted per
function**. ``pre_structural`` (lvars allocated, ctree not built) types sources 1 and 2 so the
ctree is built with the right types; ``maturity(CMAT_FINAL)`` types source 3. A hand-set lvar
type is never overridden. Every handler swallows its exceptions (decompilation must never fail
because of this pass).

Toggle: ``Edit/Camleon/Toggle OCaml type propagation`` (default OFF, store key ``"infer"``);
API ``install() / uninstall() / is_installed() / toggle() / restore()``.
"""

from __future__ import annotations

import ida_funcs
import ida_idaapi
import ida_idp
import ida_loader
import ida_nalt
import ida_typeinf

from src.core import abi, infer, patterns
from src.core.closure import decode_closure, entry_points
from src.core.closure_calls import HelperKind, find_closure_call_sites, parse_helper
from src.core.errors import CamleonAnalysisError
from src.core.heapclos import find_heap_closures
from src.core.infer import ClosureShape, StackLvar, TypeClass
from src.ida import hxorder
from src.ida import log, types
from src.ida.insn import decode_function, decode_with_names
from src.ida.reader import IdaReader
from src.modules import closure, envfields, mlvalue

try:  # Hex-Rays is optional (the plugin must work without a decompiler license)
    import ida_hexrays
except ImportError:  # pragma: no cover
    ida_hexrays = None  # type: ignore[assignment]

STORE_KEY = "infer"
VALUE_TYPE = "value"
CLOSURE_TYPE = "OCamlClosure"
ENV_MARKER = "Camleon closure environment"
_ALLOC_HELPER = "CAML_ALLOC"  # hexrays_gc.H_ALLOC (not imported: it is a Hex-Rays pass)
_APPLY_NAMES = ("APPLY", "PARTIAL")  # closure_calls.APPLY / PARTIAL (display helpers)


# --------------------------------------------------------------------------- types


class OCamlClosureType:
    """Generic closure block head ``struct OCamlClosure { value code; value closinfo; }``."""

    @classmethod
    def plugin_initialize(cls) -> bool:
        types.ensure_value_typedef()
        if types.type_exists(CLOSURE_TYPE):
            return True  # ours or the user's: never replaced
        ok = types.declare(f"struct {CLOSURE_TYPE} {{ {VALUE_TYPE} code; {VALUE_TYPE} closinfo; }};")
        if ok:
            _mark(CLOSURE_TYPE, "Camleon: head of any OCaml closure block (code pointer, closinfo)")
        return ok


def _mark(tname: str, text: str) -> None:
    tif = types.get_named_tinfo(tname)
    if tif is None:
        return
    try:
        tif.set_type_cmt(text)
    except Exception as exc:  # noqa: BLE001
        log.debug(f"cannot set type comment on {tname}: {exc}")


def _named_ptr(name: str) -> ida_typeinf.tinfo_t | None:
    base = types.get_named_tinfo(name)
    if base is None:
        return None
    ptr = ida_typeinf.tinfo_t()
    return ptr if ptr.create_ptr(base) else None


def _classify(tif: ida_typeinf.tinfo_t) -> TypeClass:
    if tif.empty():
        return TypeClass.OTHER
    if tif.is_ptr():
        return TypeClass.POINTER
    if tif.is_integral():
        return TypeClass.INTEGER
    return TypeClass.OTHER


def _is_named(tif: ida_typeinf.tinfo_t, prefix: str) -> bool:
    """Is ``tif`` a pointer (to an array of) a type whose name starts with ``prefix``?"""
    t = tif
    while t.is_ptr():
        t = t.get_pointed_object()
    return str(t).startswith(prefix)


# --------------------------------------------------------------------------- per-database caches

_db: tuple[str, str] | None = None
_roots: dict[int, frozenset[int]] = {}
_envs: dict[int, str | None] = {}
_sites: dict[int, frozenset[int]] = {}
_regsites: dict[int, tuple[infer.RegRootSite, ...]] = {}
_cmap: dict[int, object] | None = None
_findex: object | None = None
_findex_loaded = False


def _db_key() -> tuple[str, str]:
    return (
        ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "",
        ida_nalt.retrieve_input_file_md5().hex(),
    )


def _drop_caches() -> None:
    global _db, _cmap, _findex, _findex_loaded
    _db = None
    _cmap = None
    _findex = None
    _findex_loaded = False
    _roots.clear()
    _envs.clear()
    _sites.clear()
    _regsites.clear()
    envfields.forget()


def _check_db() -> None:
    """Module state must not outlive its database (idalib open/close in one process)."""
    global _db
    key = _db_key()
    if _db != key:
        _drop_caches()
        _db = key


def forget() -> None:
    """Drop everything derived from the IDB (call after the closure map or frametables change)."""
    _drop_caches()


# --------------------------------------------------------------------------- source 1: GC roots


def _frame_index():
    global _findex, _findex_loaded
    if not _findex_loaded:
        from src.modules import frametable

        _findex = frametable.load_index()
        _findex_loaded = _findex is not None  # retry until Identify All Units has built it
    return _findex


def root_slots_of(func_ea: int) -> frozenset[int]:
    """Entry-relative stack offsets that are GC roots in ``func_ea`` (empty when unknown)."""
    _check_db()
    cached = _roots.get(func_ea)
    if cached is not None:
        return cached
    out: frozenset[int] = frozenset()
    idx = _frame_index()
    func = ida_funcs.get_func(func_ea)
    if idx is not None and func is not None:
        out = infer.root_slots(idx.in_range(func.start_ea, func.end_ea))
    if idx is not None:
        _roots[func_ea] = out
    return out


def value_tinfo() -> ida_typeinf.tinfo_t | None:
    return types.get_named_tinfo(VALUE_TYPE)


def type_root_lvars(mba, func_ea: int) -> int:
    """Type the stack lvars that are GC roots as ``value``. Returns #changed."""
    roots = root_slots_of(func_ea)
    if not roots:
        return 0
    cands: list[StackLvar] = []
    for i, lv in enumerate(mba.vars):
        loc = lv.location
        if not loc.is_stkoff():
            continue
        cands.append(
            StackLvar(i, loc.stkoff(), lv.width, _classify(lv.type()), bool(lv.has_user_type))
        )
    chosen = infer.plan_value_lvars(cands, mba.stacksize, roots)
    if not chosen:
        return 0
    tif = value_tinfo()
    if tif is None:
        return 0
    n = 0
    for i in chosen:
        lv = mba.vars[i]
        if str(lv.type()) != VALUE_TYPE:
            lv.set_final_lvar_type(tif)
            n += 1
    return n


# Phase 2 / S6: register-resident roots ------------------------------------------------------


def _gc_point(retaddr: int, func_start: int) -> int | None:
    """Address that stands for a GC point in address-hull reasoning (see ``RegRootSite``).

    The call that returns to ``retaddr`` is usually the ``call caml_call_gc`` of a slow-path stub
    that sits after the function's ``ret`` and is reached by exactly one conditional jump; that
    jump is the point. A call that is not a jump target is its own point. ``None``: ambiguous
    (several jumps into the stub) or no instruction before ``retaddr``.
    """
    import ida_bytes
    import idautils

    call_ea = ida_bytes.prev_head(retaddr, func_start)
    if call_ea == ida_idaapi.BADADDR or call_ea < func_start:
        return None
    jumps = [x for x in idautils.CodeRefsTo(call_ea, 0) if x != call_ea]
    if not jumps:
        return call_ea
    return jumps[0] if len(jumps) == 1 else None


def reg_sites_of(func_ea: int) -> tuple[infer.RegRootSite, ...]:
    """GC points of ``func_ea`` with live register roots (empty when unknown)."""
    _check_db()
    cached = _regsites.get(func_ea)
    if cached is not None:
        return cached
    out: list[infer.RegRootSite] = []
    idx = _frame_index()
    func = ida_funcs.get_func(func_ea)
    if idx is not None and func is not None:
        for d, regs in infer.reg_roots_of(idx.in_range(func.start_ea, func.end_ea)):
            point = _gc_point(d.retaddr, func.start_ea)
            if point is not None:
                out.append(infer.RegRootSite(point, regs))
    res = tuple(out)
    if idx is not None:
        _regsites[func_ea] = res
    return res


def _reg_name_of(mreg: int) -> str:
    return ida_idp.get_reg_name(ida_hexrays.mreg2reg(mreg, abi.WORD_SIZE), abi.WORD_SIZE) or ""


class _RefHulls(ida_hexrays.minsn_visitor_t if ida_hexrays else object):
    """Lowest / highest instruction address that mentions each wanted lvar (definitions + uses)."""

    def __init__(self, wanted: set[int]) -> None:
        super().__init__()
        self.wanted = wanted
        self.hull: dict[int, tuple[int, int]] = {}
        self.helper_defs: set[int] = set()  # lvars that receive the result of a helper call

    @staticmethod
    def _helper_call(ins) -> bool:
        """``call $CAML_ALLOC`` (built by ``hexrays_gc``, typed ``value *`` after this pass ran)."""
        return (
            ins.opcode == ida_hexrays.m_call and ins.l.t == ida_hexrays.mop_h
            and ins.l.helper == _ALLOC_HELPER
        )  # fmt: skip

    def visit_minsn(self) -> int:
        ins = self.curins
        wanted, hull, ea = self.wanted, self.hull, ins.ea
        # ``v = CAML_ALLOC(..)`` gets its pointer type later; ``value`` would hide it
        if self._helper_call(ins) and ins.d.t == ida_hexrays.mop_l and ins.d.l.idx in wanted:
            self.helper_defs.add(ins.d.l.idx)
        elif (
            ins.opcode == ida_hexrays.m_mov and ins.l.t == ida_hexrays.mop_d
            and self._helper_call(ins.l.d) and ins.d.t == ida_hexrays.mop_l and ins.d.l.idx in wanted
        ):  # fmt: skip
            self.helper_defs.add(ins.d.l.idx)

        class _Op(ida_hexrays.mop_visitor_t):
            def visit_mop(self_, op, tif, is_target) -> int:  # noqa: N805, ANN001
                if op.t == ida_hexrays.mop_l and op.l.idx in wanted:
                    lo, hi = hull.get(op.l.idx, (ea, ea))
                    hull[op.l.idx] = (min(lo, ea), max(hi, ea))
                return 0

        ins.for_all_ops(_Op())
        return 0


def type_register_roots(mba, func_ea: int) -> int:
    """Type register lvars that hold a live GC root at a GC point as ``value``. Returns #changed.

    Only lvars that are the sole occupant of the register around the point (see
    ``infer.plan_register_roots``); only integer-typed lvars are retyped, never one with a user
    type or one that receives a ``CAML_ALLOC`` result. Needs the frametable index (Identify All
    Units).
    """
    sites = reg_sites_of(func_ea)
    if not sites:
        return 0
    regs = frozenset().union(*(s.regs for s in sites))
    cands: dict[int, tuple[str, int, TypeClass, bool, int | None]] = {}
    for i, lv in enumerate(mba.vars):
        loc = lv.location
        if not loc.is_reg1():
            continue
        name = _reg_name_of(loc.reg1())
        if name in regs:
            # an argument is defined on entry, before any instruction mentions it
            entry = lv.defea if lv.is_arg_var and lv.defea != ida_idaapi.BADADDR else None
            cands[i] = (name, lv.width, _classify(lv.type()), bool(lv.has_user_type), entry)
    if not cands:
        return 0
    finder = _RefHulls(set(cands))
    mba.for_all_topinsns(finder)
    lvars = []
    for i, (name, width, cls, user, entry) in cands.items():
        if i not in finder.hull and entry is None:
            continue
        lo, hi = finder.hull.get(i, (entry, entry))
        if i in finder.helper_defs:
            cls = TypeClass.OTHER  # still occupies the register, but is not ours to retype
        lvars.append(infer.RegLvar(i, name, width, cls, user, min(lo, entry or lo), hi))
    chosen = infer.plan_register_roots(lvars, sites)
    tif = value_tinfo() if chosen else None
    if tif is None:
        return 0
    n = 0
    for i in chosen:
        lv = mba.vars[i]
        if str(lv.type()) != VALUE_TYPE:
            lv.set_final_lvar_type(tif)
            n += 1
    return n


# --------------------------------------------------------------------------- source 2: environments


def _read_qword(ea: int) -> int | None:
    import ida_bytes

    return ida_bytes.get_qword(ea) if ida_bytes.is_mapped(ea) else None


def _shape_of_function(func_ea: int) -> tuple[ClosureShape, int] | None:
    """``(shape, k)`` of the closure block function ``func_ea`` belongs to (``k`` = its index)."""
    global _cmap
    if _cmap is None:
        _cmap = dict(closure.load_closure_map())
    entry = _cmap.get(func_ea)
    if entry is None or not entry.has_env:  # type: ignore[attr-defined]
        return None
    if entry.kind == "static":  # type: ignore[attr-defined]
        block = decode_closure(IdaReader(), entry.block_ea)  # type: ignore[attr-defined]
        for k, ep in enumerate(entry_points(block)):
            if ep == func_ea:
                return infer.shape_from_block(block), k
        return None
    # heap: replay the allocation sequence of the function containing the header store
    holder = ida_funcs.get_func(entry.block_ea)  # type: ignore[attr-defined]
    if holder is None:
        return None
    from src.modules import symbol

    profile = symbol.detect_idb_profile()
    insns, names = decode_with_names(holder.start_ea)
    allocs = patterns.find_alloc_inline(insns, profile, names) + patterns.find_alloc_call(
        insns, profile, names
    )
    for hc in find_heap_closures(insns, allocs, _read_qword):
        if hc.header_ea != entry.block_ea:  # type: ignore[attr-defined]
            continue
        wosize = hc.funcs[0].wosize
        shape = infer.shape_from_offsets([(f.offset_words, f.arity) for f in hc.funcs], wosize)
        if shape is None:
            return None
        for k, f in enumerate(sorted(hc.funcs, key=lambda f: f.offset_words)):
            if f.entry == func_ea:
                return shape, k
    return None


def _member_names(fields: list[str]) -> list[str]:
    return [f.split()[-1].lstrip("*") for f in fields]


def _layout_matches(tif: ida_typeinf.tinfo_t, fields: list[str], size: int) -> bool:
    """Does the existing type have exactly the members (names, order) and size we rely on?"""
    udt = ida_typeinf.udt_type_data_t()
    if not tif.get_udt_details(udt):
        return False
    return tif.get_size() == size and [m.name for m in udt] == _member_names(fields)


def ensure_env_struct(shape: ClosureShape, k: int) -> str | None:
    """Name of the struct for the environment pointer of function ``k`` (created if missing).

    An existing type of that name is used when it has the layout we need (the static-closure
    struct of WP1.1 does by construction); a *different* type of that name (the user's own) is
    never replaced and the parameter is left alone. ``None`` when no struct can be provided.
    """
    block = infer.env_block(shape, k)
    if block is None:
        return None
    name = infer.env_type_name(shape, k)
    fields = closure.closure_struct_fields(block)
    existing = types.get_named_tinfo(name)
    if existing is not None:
        if _layout_matches(existing, fields, block.header.wosize * abi.WORD_SIZE):
            return name
        log.debug(f"type propagation: {name} exists with another layout, not used")
        return None
    if not (types.type_exists(closure.CLOSINFO_TYPE) and types.type_exists(mlvalue.HEADER_TYPE)):
        return None  # base types not registered yet (run Identify first)
    types.ensure_value_typedef()
    if not types.ensure_struct(name, fields):
        return None
    _mark(name, f"{ENV_MARKER}: block of {len(shape.arities)} function(s), wosize {shape.wosize}")
    return name


def env_type_of(func_ea: int) -> str | None:
    """Struct name for the ``env`` parameter of ``func_ea`` (``None``: no env / unknown)."""
    global _cmap
    _check_db()
    if func_ea in _envs:
        return _envs[func_ea]
    name: str | None = None
    if _cmap is None:
        _cmap = dict(closure.load_closure_map())
    try:
        name = envfields.env_struct_for(func_ea)  # Phase 2 / S7: Env_<fun> with named fields
        if name is None:  # no creation site / analysis failed: the shape struct (env0, env1...)
            res = _shape_of_function(func_ea)
            if res is not None:
                name = ensure_env_struct(*res)
    except (CamleonAnalysisError, ValueError) as exc:
        log.debug(f"type propagation: no environment layout for {log.fmt_ea(func_ea)}: {exc}")
    if _cmap:
        _envs[func_ea] = name
    else:
        _cmap = None  # no closure map yet (before Identify All Units): look again next time
    return name


def _reg_number(name: str) -> int:
    return ida_hexrays.reg2mreg(ida_idp.str2reg(name))


def type_env_lvar(mba, func_ea: int) -> bool:
    """Type the ``env`` parameter (the argument after the OCaml ones) as a closure block pointer."""
    name = env_type_of(func_ea)
    if name is None:
        return False
    entry = _cmap.get(func_ea) if _cmap else None
    if entry is None:
        return False
    nargs = abs(entry.arity)  # type: ignore[attr-defined]
    if nargs >= len(abi.INT_ARG_REGS):
        return False  # the environment of a 10+ argument function is passed on the stack
    reg = _reg_number(abi.INT_ARG_REGS[nargs])
    ptr = _named_ptr(name)
    if ptr is None:
        return False
    for lv in mba.vars:
        loc = lv.location
        if not (lv.is_arg_var and loc.is_reg1() and loc.reg1() == reg) or lv.has_user_type:
            continue
        if str(lv.type()) != str(ptr) and lv.set_lvar_type(ptr):
            return True
    return False


def type_functor_args(mba, func_ea: int) -> bool:
    """Phase 2 / S4: type the argument module parameters of a functor body (``a0`` of ``Make``) as
    pointers to the struct all its application sites agree on, so ``Field(a0, 1)`` reads ``a0->f``."""
    from src.modules import submod

    row = submod.functor_arg_types(func_ea)
    if not row:
        return False
    changed = False
    for p, name in enumerate(row):
        if not name or p >= len(abi.INT_ARG_REGS):
            continue
        ptr = _named_ptr(name)
        if ptr is None:
            continue
        reg = _reg_number(abi.INT_ARG_REGS[p])
        for lv in mba.vars:
            loc = lv.location
            if not (lv.is_arg_var and loc.is_reg1() and loc.reg1() == reg) or lv.has_user_type:
                continue
            if str(lv.type()) != str(ptr) and lv.set_lvar_type(ptr):
                changed = True
    return changed


# --------------------------------------------------------------------------- source 3: callees


def _strip(e):
    while e.op == ida_hexrays.cot_cast:
        e = e.x
    return e


def _word_zero_base(callee):
    """``g`` when ``callee`` is ``*g`` / ``g[0]`` / ``g->code`` (word 0 of ``g``)."""
    c = _strip(callee)
    if c.op == ida_hexrays.cot_ptr:
        return c.x
    if c.op == ida_hexrays.cot_idx and _strip(c.y).op == ida_hexrays.cot_num and c.y.numval() == 0:
        return c.x
    if c.op == ida_hexrays.cot_memptr and c.m == 0:
        return c.x
    return None


def callee_var(call, proven: frozenset[int] = frozenset()) -> tuple[int, bool] | None:
    """Index of the lvar applied as a closure by ``call`` (a ``cot_call``), if it is a plain one.

    Recognises the call before and after ``hexrays_closure``: ``APPLY(f, ...)`` / ``PARTIAL(f,
    ...)`` (``f`` first), ``caml_applyN(..., f)`` and the raw ``(*f)(x, f)``. A raw indirect call
    counts when the closure is its last argument *or* when the instruction was proven a closure
    call by the machine code (``proven``: ``closure_calls.find_closure_call_sites``), which also
    covers the argument-less form Hex-Rays prints when the closure view is off. The result is
    ``(lvar index, whether the callee is a load through that variable)``.
    """
    x, n = call.x, call.a.size()
    if x.op == ida_hexrays.cot_helper:
        if x.helper not in _APPLY_NAMES or n == 0:
            return None
        f = _strip(call.a[0])
    elif x.op == ida_hexrays.cot_obj:
        import ida_name

        h = parse_helper(ida_name.get_name(x.obj_ea) or "")
        if h is None or n == 0 or n >= len(abi.INT_ARG_REGS):
            # every generated helper takes the closure as its last argument; with 10 or more
            # arguments it travels in Caml_state->extra_params (see _scan_block)
            return None
        f = _strip(call.a[n - 1])
    else:
        base = _word_zero_base(x)
        if base is None:
            return None
        b = _strip(base)
        if b.op != ida_hexrays.cot_var:
            return None
        last = _strip(call.a[n - 1]) if n else None
        same_last = last is not None and last.op == ida_hexrays.cot_var and last.v.idx == b.v.idx
        if not (same_last or call.ea in proven):
            return None
        return b.v.idx, True
    return (f.v.idx, False) if f.op == ida_hexrays.cot_var else None


def _extra_slot(e) -> int | None:
    """``i`` when ``e`` is ``Caml_state->extra_params[i]``, else ``None``."""
    from src.modules import hexrays_closure

    if e.op != ida_hexrays.cot_idx or _strip(e.y).op != ida_hexrays.cot_num:
        return None
    m = e.x
    if m.op not in (ida_hexrays.cot_memptr, ida_hexrays.cot_memref):
        return None
    if _strip(m.x).op != ida_hexrays.cot_var or m.m != hexrays_closure.extra_params_range()[0]:
        return None
    return int(e.y.numval())


# parents that read or write through the pointee layout of a variable (struct stride, offsets)
_LAYOUT_PARENTS = (
    ida_hexrays.cot_idx, ida_hexrays.cot_ptr, ida_hexrays.cot_add, ida_hexrays.cot_sub,
    ida_hexrays.cot_memptr, ida_hexrays.cot_memref, ida_hexrays.cot_ref,
) if ida_hexrays else ()  # fmt: skip


class _CalleeFinder(ida_hexrays.ctree_visitor_t if ida_hexrays else object):
    """Variables applied as closures (``vars``) and how often each is used through its pointee.

    A block that is both built with ``v[k] = ...`` and applied (the partial applications of the
    entry function) keeps the type Hex-Rays gave it: ``OCamlClosure *`` would turn ``v[2]`` into
    a different offset. ``layout[v]`` counts the dereferences / offset arithmetic on ``v``,
    ``derefs[v]`` the ones that are just the callee load of a closure call; a variable is
    retypable when they are equal.
    """

    def __init__(self, proven: frozenset[int]) -> None:
        super().__init__(ida_hexrays.CV_PARENTS)
        self.proven = proven
        self.vars: set[int] = set()
        self.layout: dict[int, int] = {}
        self.derefs: dict[int, int] = {}

    def _parent(self):
        """Nearest ancestor expression that is not a cast (``None`` for a statement)."""
        for i in range(self.parents.size() - 1, -1, -1):
            it = self.parents[i]
            if not it.is_expr():
                return None
            if it.cexpr.op != ida_hexrays.cot_cast:
                return it.cexpr
        return None

    def visit_insn(self, ins) -> int:
        if ins.op == ida_hexrays.cit_block:
            try:
                self._scan_block(list(ins.cblock))
            except Exception as exc:  # noqa: BLE001
                log.debug(f"type propagation: block scan failed: {exc!r}")
        return 0

    def _scan_block(self, items: list) -> None:
        """``caml_applyN`` with N >= 10: the closure was stored to ``extra_params[N - 10]``.

        ``hexrays_closure`` folds those stores into ``APPLY(f, ...)``; looking at the stores makes
        the answer the same whichever pass runs first.
        """
        for i, st in enumerate(items):
            if st.op == ida_hexrays.cit_expr:
                ex = st.cexpr
            elif st.op == ida_hexrays.cit_return:
                ex = st.creturn.expr
            else:
                continue
            call = _strip(ex.y) if ex.op == ida_hexrays.cot_asg else _strip(ex)
            if call.op != ida_hexrays.cot_call or call.x.op != ida_hexrays.cot_obj:
                continue
            import ida_name

            h = parse_helper(ida_name.get_name(call.x.obj_ea) or "")
            have = len(abi.INT_ARG_REGS)
            if h is None or h.kind is not HelperKind.APPLY or call.a.size() != have:
                continue
            want = h.nargs - have  # the closure is the last of the h.nargs + 1 arguments
            j = i - 1
            while j >= 0 and items[j].op == ida_hexrays.cit_expr and items[j].cexpr.op == ida_hexrays.cot_asg:
                k = _extra_slot(items[j].cexpr.x)
                if k == want:
                    f = _strip(items[j].cexpr.y)
                    if f.op == ida_hexrays.cot_var:
                        self.vars.add(f.v.idx)
                    break
                j -= 1

    def visit_expr(self, e) -> int:
        if e.op == ida_hexrays.cot_var:
            p = self._parent()
            if p is not None and p.op in _LAYOUT_PARENTS:
                self.layout[e.v.idx] = self.layout.get(e.v.idx, 0) + 1
        elif e.op == ida_hexrays.cot_call:
            try:
                res = callee_var(e, self.proven)
            except Exception as exc:  # noqa: BLE001
                log.debug(f"type propagation: callee scan failed: {exc!r}")
                res = None
            if res is not None:
                idx, deref = res
                self.vars.add(idx)
                if deref:
                    self.derefs[idx] = self.derefs.get(idx, 0) + 1
        return 0

    def retypable(self) -> list[int]:
        return sorted(v for v in self.vars if self.layout.get(v, 0) == self.derefs.get(v, 0))


def closure_call_sites(func_ea: int) -> frozenset[int]:
    """Addresses of the one-argument closure calls of a function, proven from its instructions."""
    _check_db()
    got = _sites.get(func_ea)
    if got is None:
        got = frozenset(s.ea for s in find_closure_call_sites(decode_function(func_ea)))
        _sites[func_ea] = got
    return got


def type_callee_lvars(cfunc) -> int:
    """Type the lvars applied as closures ``OCamlClosure *``. Returns #changed."""
    finder = _CalleeFinder(closure_call_sites(cfunc.entry_ea))
    finder.apply_to(cfunc.body, None)
    todo = finder.retypable()
    if not todo:
        return 0
    ptr = _named_ptr(CLOSURE_TYPE)
    if ptr is None:
        return 0
    lvars = cfunc.get_lvars()
    n = 0
    for idx in todo:
        if idx >= len(lvars):
            continue
        lv = lvars[idx]
        if lv.has_user_type:
            continue
        t = lv.type()
        if not infer.is_callee_type_weak(_classify(t), _is_named(t, "OCamlClosure")):
            continue
        if lv.set_lvar_type(ptr):
            n += 1
    return n


# --------------------------------------------------------------------------- the hooks


class _InferHooks(ida_hexrays.Hexrays_Hooks if ida_hexrays else object):
    def pre_structural(self, ct, cfunc, g) -> int:  # lvars allocated, no ctree yet
        try:
            mba = cfunc.mba
            type_root_lvars(mba, mba.entry_ea)
            type_register_roots(mba, mba.entry_ea)
            type_env_lvar(mba, mba.entry_ea)
            type_functor_args(mba, mba.entry_ea)
        except Exception as exc:  # noqa: BLE001 - decompilation must never fail because of us
            log.debug(f"type propagation: typing failed: {exc!r}")
        return 0

    def maturity(self, cfunc, new_maturity) -> int:
        if new_maturity == ida_hexrays.CMAT_FINAL:
            try:
                type_callee_lvars(cfunc)
            except Exception as exc:  # noqa: BLE001
                log.debug(f"type propagation: callee typing failed: {exc!r}")
        return 0


_hooks: _InferHooks | None = None


def is_installed() -> bool:
    return _hooks is not None


def prepare_types() -> bool:
    """Types the pass needs: ``value`` and ``OCamlClosure`` (idempotent)."""
    return OCamlClosureType.plugin_initialize()


def install() -> bool:
    """Start propagating types in every decompilation (idempotent). True when active."""
    global _hooks
    if ida_hexrays is None or not ida_hexrays.init_hexrays_plugin():
        return False
    if _hooks is not None:  # re-hook with fresh caches: the previous database may be gone
        hxorder.detach("infer")
        _hooks = None
    prepare_types()
    _drop_caches()
    h = _InferHooks()
    if not hxorder.attach("infer", h):
        log.error("cannot install the type-propagation Hex-Rays hooks")
        return False
    _hooks = h
    return True


def uninstall() -> None:
    global _hooks
    if _hooks is not None:
        hxorder.detach("infer")
        _hooks = None
    _drop_caches()


def _stored() -> bool:
    from src.modules import program

    return bool(program.load_store().get(STORE_KEY, False))


def _store(flag: bool) -> None:
    from src.modules import program

    store = program.load_store()
    if bool(store.get(STORE_KEY, False)) != flag:
        program.save_store({**store, STORE_KEY: flag})


def restore() -> None:
    """Re-install the hooks if the IDB had type propagation enabled (call at database open)."""
    if _stored():
        install()


def toggle() -> None:
    """Action: switch OCaml type propagation on/off (persisted in the IDB)."""
    if is_installed():
        uninstall()
        _store(False)
        log.info("OCaml type propagation: OFF")
    else:
        if _frame_index_missing():
            log.info("type propagation: no frametable index yet (run Identify All Units): GC-root typing idle")
        if install():
            _store(True)
            log.info("OCaml type propagation: ON")
    from src.ida import hexrays_views

    hexrays_views.refresh_all()


def enable() -> bool:
    """Turn type propagation on and remember it (called by Identify All Units, after the
    frametables are indexed). Drops caches so a re-run sees the new closure map/frametables."""
    forget()
    if not install():
        return False
    _store(True)
    log.info("OCaml type propagation: on")
    return True


def _frame_index_missing() -> bool:
    from src.modules import frametable

    return frametable.load_index() is None


__all__ = ["install", "uninstall", "is_installed", "toggle", "restore", "forget", "enable"]
