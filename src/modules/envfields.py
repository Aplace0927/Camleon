"""Named, typed closure environments and closure call relations (Phase 2 / S7).

IDA side of :mod:`src.core.envflow` (value origins) and :mod:`src.core.envfields` (names).

**Environment structs.** The ``env`` parameter of the code of a closure is typed with a struct of
its own, ``Env_<function>``, whose members are the words of the closure block seen from that
function: ``code``, ``closinfo`` (``full_app``), then one member per captured variable. The
member name comes from what the *creating* code stores there (``make_adder_a0`` = the first
parameter of ``make_adder``; ``f_add`` = the closure of ``add``; ``add3`` = a module field...),
the type from what is known about it: a closure stored by the creator is
``Env_<its function> *`` (or ``OCamlClosure *`` when it captures nothing), a word that the code of
the closure itself calls through is ``OCamlClosure *``, everything else is ``value``. A closure
stored inside another closure's environment therefore chains: ``env->g->f_add``... Pseudocode then
reads ``ml_add(a0, env->make_adder_a0)`` and ``APPLY(env->g, a0)``.

Structs are created on demand from Hex-Rays hooks (``infer_apply``), never replace a type the user
owns, and upgrade a member only while it still has the generic name ``env<j>`` (a name changed by
hand is kept). Nothing here is stored per function.

**Call relations.** :func:`call_targets` resolves, per function, the closure calls whose callee
is statically known (closure allocated in the same function, a word of the environment, a static
closure); :func:`link_closure_calls` records them as code xrefs call-site -> function so IDA's
xrefs and call graph show them (tracked in the store key ``closure_xrefs``: idempotent, removed
again by :func:`unlink_closure_calls`, and ``XREF_USER`` so re-analysis does not drop them).

Limits (all fall back to the generic ``env<j>`` / no relation): origins are tracked on straight-line
code only; a closure created at several places is described by its first creation site; a closure
passed as argument is unknown (no inter-procedural propagation).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ida_bytes
import ida_funcs
import ida_idaapi
import ida_name
import ida_nalt
import ida_loader
import ida_segment
import ida_typeinf
import ida_xref
import idautils

from src.core import abi, envfields as names
from src.core import infer
from src.core.arity import ClosureEntry
from src.core.closure import decode_closure, entry_points
from src.core.envflow import OK, CreationSite, Flow, Origin, analyse, site_function
from src.core.errors import CamleonAnalysisError
from src.core.infer import ClosureShape
from src.ida import log, types
from src.ida.insn import decode_with_names
from src.ida.reader import IdaReader

STORE_KEY = "closure_xrefs"
ENV_MARKER = "Camleon closure environment"
CLOSURE_TYPE = "OCamlClosure"
VALUE_TYPE = "value"
CLOSINFO_TYPE = "OCamlClosinfo"
HEADER_TYPE = "OCamlBlockHeader"
_MAX_DEPTH = 6  # chain of environments followed when naming a captured closure


@dataclass(slots=True)
class Field:
    """One captured word of a closure environment."""

    rel_word: int  # word index from the ``env`` pointer
    name: str
    closure: bool  # holds a closure (stored as one, or called through by the closure's code)
    targets: frozenset[int] = frozenset()  # code entries of the closure stored here, if known
    mod: str | None = None  # S4: struct of the module this word holds (a functor argument)


@dataclass(slots=True)
class EnvFacts:
    shape: ClosureShape
    k: int
    fields: list[Field]
    holder: int = 0  # creating function (0: static closure)
    siblings: list[int] = field(default_factory=list)  # code entries of the whole block

    def field_at(self, rel_word: int) -> Field | None:
        return next((f for f in self.fields if f.rel_word == rel_word), None)


# --------------------------------------------------------------------------- per-database caches
_db: tuple[str, str] | None = None
_cmap: dict[int, ClosureEntry] | None = None
_flows: dict[int, Flow | None] = {}
_facts: dict[int, EnvFacts | None] = {}
_struct_names: dict[int, str | None] = {}
_collide: set[int] | None = None
_user_ranges: list[tuple[int, int]] | None = None
_sep: str | None = None
_building: set[int] = set()


def _db_key() -> tuple[str, str]:
    return (ida_loader.get_path(ida_loader.PATH_TYPE_IDB) or "", ida_nalt.retrieve_input_file_md5().hex())


def forget() -> None:
    """Drop everything derived from the IDB (call when closure map / prototypes change)."""
    global _db, _cmap, _collide, _sep, _user_ranges
    _db = None
    _user_ranges = None
    _cmap = None
    _collide = None
    _sep = None
    global _mod_closures
    _mod_closures = None
    _flows.clear()
    _facts.clear()
    _struct_names.clear()
    _building.clear()


def _check_db() -> None:
    global _db
    key = _db_key()
    if _db != key:
        forget()
        _db = key


def closure_map() -> dict[int, ClosureEntry]:
    global _cmap
    _check_db()
    if _cmap is None:
        from src.modules import closure

        _cmap = dict(closure.load_closure_map())
    return _cmap


def _prefer_sep() -> str | None:
    global _sep
    if _sep is None:
        from src.modules import symbol

        _sep = symbol.detect_idb_profile().symbol_sep
    return _sep


def _fname(ea: int) -> str:
    return ida_name.get_name(ea) or f"sub_{ea:X}"


def _label(ea: int) -> str:
    return names.label(_fname(ea), _prefer_sep())


# --------------------------------------------------------------------------- flows


def _got_target(target: int) -> int | None:
    """Address stored in the GOT slot ``target`` (``None`` when ``target`` is not in a GOT)."""
    seg = ida_segment.getseg(target)
    if seg is None or not (ida_segment.get_segm_name(seg) or "").startswith(".got"):
        return None
    return ida_bytes.get_qword(target) if ida_bytes.is_mapped(target) else None


def _params_of(func_ea: int) -> tuple[int | None, bool]:
    """``(number of OCaml register parameters, has env)`` from the function's type, else the
    closure map; ``(None, False)`` when neither is known."""
    tif = types.func_tinfo(func_ea)
    if tif is not None and tif.is_func():
        ftd = ida_typeinf.func_type_data_t()
        if tif.get_func_details(ftd) and ftd.size() > 0:
            n = ftd.size()
            has_env = ftd[n - 1].name == "env"
            return (n - 1 if has_env else n), has_env
    e = closure_map().get(func_ea)
    if e is not None:
        return abs(e.arity), e.has_env
    return None, False


def flow_of(func_ea: int) -> Flow | None:
    """Origin analysis of the function at ``func_ea`` (cached; ``None`` when it cannot run)."""
    _check_db()
    if func_ea in _flows:
        return _flows[func_ea]
    out: Flow | None = None
    f = ida_funcs.get_func(func_ea)
    if f is not None:
        try:
            insns, nm = decode_with_names(f.start_ea)
            nparams, has_env = _params_of(f.start_ea)
            out = analyse(insns, nm, nparams=nparams, has_env=has_env, resolve_got=_got_target)
        except Exception as exc:  # noqa: BLE001 - a bad function must not stop the others
            log.debug(f"env fields: flow of {log.fmt_ea(func_ea)} failed: {exc!r}")
    _flows[func_ea] = out
    return out


# --------------------------------------------------------------------------- creation sites


def _static_closure_entries(addr: int) -> tuple[int, ...] | None:
    """Code entries of the static closure block at ``addr`` (``None`` if it is not one)."""
    try:
        block = decode_closure(IdaReader(), addr)
    except (CamleonAnalysisError, ValueError):
        return None
    return tuple(e for e in entry_points(block) if e)


def _site_for(entry: int) -> tuple[CreationSite, int, int] | None:
    """``(site, k, holder)`` of the heap closure block that contains function ``entry``."""
    ce = closure_map().get(entry)
    if ce is None or ce.kind != "heap":
        return None
    holder = ida_funcs.get_func(ce.block_ea)
    if holder is None:
        return None
    flow = flow_of(holder.start_ea)
    if flow is None:
        return None
    best = None
    for s in flow.sites:
        for k, f in enumerate(s.funcs):
            if f.entry == entry:
                if s.header_ea == ce.block_ea:
                    return s, k, holder.start_ea
                best = best or (s, k, holder.start_ea)
    return best


def _shape_of_site(s: CreationSite) -> ClosureShape | None:
    return infer.shape_from_offsets([(f.offset_words, f.arity) for f in s.funcs], s.wosize)


def _data_name(addr: int) -> str | None:
    """Name of the global word at ``addr``: its own name, or the member of the struct it is in
    (module blocks are ``OCamlModule_<Unit>`` structs: the member is the binding name)."""
    sp = _prefer_sep()
    nm = ida_name.get_name(addr)
    if nm:
        return names.data_label(nm, sp)
    head = ida_bytes.get_item_head(addr)
    if head == ida_idaapi.BADADDR or head >= addr or not ida_name.get_name(head):
        return None
    tif = ida_typeinf.tinfo_t()
    udt = ida_typeinf.udt_type_data_t()
    if ida_nalt.get_tinfo(tif, head) and tif.get_udt_details(udt):
        for m in udt:
            if m.offset == (addr - head) * 8 and m.name:
                return names.sanitize(m.name)
    return None


_mod_closures: dict[int, int | None] | None = None


def _module_field_closure(addr: int) -> int | None:
    """Code entry of the static closure held by module field ``addr`` (WP1.5 data), if any."""
    global _mod_closures
    _check_db()
    if _mod_closures is None:
        from src.core.modblock import K_CLOSURE
        from src.modules import modblock, program

        _mod_closures = {}
        with modblock.doc_session():
            for u in program.get_program_model().units:
                if u.module_block is None:
                    continue
                for mf in modblock.module_fields(u.name):
                    if mf.kind == K_CLOSURE and mf.value:
                        ents = _static_closure_entries(mf.value)
                        _mod_closures[u.module_block + mf.index * abi.WORD_SIZE] = ents[0] if ents else None
    return _mod_closures.get(addr)


def returned_closures(func_ea: int) -> frozenset[int] | None:
    """Code entries of the closures the function at ``func_ea`` returns (``None`` unless every
    ``ret`` returns a closure allocated in the function or a static one)."""
    flow = flow_of(func_ea)
    if flow is None or not flow.returns:
        return None
    out: set[int] = set()
    for o in flow.returns:
        if o.kind is OK.ALLOC:
            hit = site_function(flow.sites, o)
            if hit is None:
                return None
            out.add(hit[0].funcs[hit[1]].entry)
        elif o.kind is OK.SYM and (ents := _static_closure_entries(o.a)):
            out.add(ents[0])
        else:
            return None
    return frozenset(out)


def _describe(o: Origin, holder: int, hflow: Flow | None, depth: int) -> tuple[str | None, bool, frozenset[int]]:
    """``(field name, holds a closure, code entries)`` of a stored origin, seen from ``holder``."""
    match o.kind:
        case OK.PARAM:
            called = hflow is not None and any(
                c.closure.kind is OK.PARAM and c.closure.a == o.a for c in hflow.calls
            )
            return names.param_name(_label(holder), o.a), called, frozenset()
        case OK.ENVFIELD:
            if depth >= _MAX_DEPTH:
                return None, False, frozenset()
            hf = env_facts(holder, depth + 1)
            f = hf.field_at(o.a) if hf is not None else None
            return (f.name, f.closure, f.targets) if f is not None else (None, False, frozenset())
        case OK.SYM:
            ents = _static_closure_entries(o.a)
            if ents:
                return names.closure_name(_label(ents[0])), True, frozenset(ents[:1])
            f = ida_funcs.get_func(o.a)
            if f is not None and f.start_ea == o.a:
                return names.closure_name(_label(o.a)), True, frozenset({o.a})
            return _data_name(o.a), False, frozenset()
        case OK.MEMSYM:
            code = _module_field_closure(o.a)
            return _data_name(o.a), code is not None, frozenset({code} if code else ())
        case OK.ALLOC:
            hit = site_function(hflow.sites, o) if hflow is not None else None
            if hit is not None:
                code = hit[0].funcs[hit[1]].entry
                return names.closure_name(_label(code)), True, frozenset({code})
            return None, False, frozenset()
        case OK.CALL:
            if o.a and ida_funcs.get_func(o.a) is not None:
                ret = returned_closures(o.a)
                return names.call_name(_label(o.a)), ret is not None, ret or frozenset()
            return None, False, frozenset()
        case OK.IMM:
            return names.int_name(o.a), False, frozenset()
    return None, False, frozenset()


def _module_type_of(o: Origin, holder: int, depth: int) -> str | None:
    """S4: struct of the module a stored word holds: parameter ``i`` of a functor whose
    application sites agree (``X`` of ``Make``), or a word of the creator's environment that is."""
    if o.kind is OK.PARAM:
        from src.modules import submod

        return submod.functor_arg_type(holder, o.a)
    if o.kind is OK.ENVFIELD and depth < _MAX_DEPTH:
        hf = env_facts(holder, depth + 1)
        f = hf.field_at(o.a) if hf is not None else None
        return f.mod if f is not None else None
    return None


def env_facts(entry: int, depth: int = 0) -> EnvFacts | None:
    """Field names/kinds of the environment of the closure function at ``entry``."""
    _check_db()
    if entry in _facts:
        return _facts[entry]
    _facts[entry] = None  # recursion guard (a closure that stores a word of itself)
    res = _compute_facts(entry, depth)
    _facts[entry] = res
    return res


def _compute_facts(entry: int, depth: int) -> EnvFacts | None:
    ce = closure_map().get(entry)
    if ce is None or not ce.has_env:
        return None
    # the code of the closure itself: which of its environment words does it call through?
    own = flow_of(entry)
    called = {c.closure.a for c in own.calls if c.closure.kind is OK.ENVFIELD} if own else set()
    hit = _site_for(entry)
    if hit is not None:
        site, k, holder = hit
        shape = _shape_of_site(site)
        if shape is None:
            return None
        hflow = flow_of(holder)
        base = site.funcs[k].offset_words
        fields: list[Field] = []
        for j, origin in enumerate(site.env):
            rel = site.env_start + j - base
            nm, is_clo, targets = _describe(origin, holder, hflow, depth)
            fields.append(
                Field(rel, nm or names.generic_name(j), is_clo or rel in called, targets,
                      _module_type_of(origin, holder, depth))
            )  # fmt: skip
        sib = [f.entry for f in site.funcs]
        return EnvFacts(shape, k, fields, holder, sib)
    return _static_facts(entry, called)


def _static_facts(entry: int, called: set[int]) -> EnvFacts | None:
    ce = closure_map().get(entry)
    if ce is None or ce.kind != "static":
        return None
    try:
        block = decode_closure(IdaReader(), ce.block_ea)
    except (CamleonAnalysisError, ValueError):
        return None
    eps = entry_points(block)
    if entry not in eps:
        return None
    k = eps.index(entry)
    shape = infer.shape_from_block(block)
    base = block.funcs[k].offset_words
    fields = []
    for j, w in enumerate(block.env):
        rel = block.env_start_words + j - base
        o = Origin(OK.SYM, w) if w and not w & 1 and ida_bytes.is_mapped(w) else Origin(OK.IMM, w)
        nm, is_clo, targets = _describe(o, entry, None, _MAX_DEPTH)
        fields.append(Field(rel, nm or names.generic_name(j), is_clo or rel in called, targets))
    return EnvFacts(shape, k, fields, 0, [e for e in eps])


# --------------------------------------------------------------------------- structs


def _in_user_unit(ea: int) -> bool:
    """``ea`` lies in the code of a non-Stdlib unit.

    The ranges are read from the stored program model once per database: loading the model is a
    json decode of the whole store (60 ms on a compiler binary) and this runs for every closure.
    """
    global _user_ranges
    if _user_ranges is None:
        from src.modules import program

        _user_ranges = [u.code for u in program.get_program_model().units if not u.is_stdlib]
    return any(lo <= ea < hi for lo, hi in _user_ranges)


def struct_name_of(entry: int) -> str:
    """``Env_<label>`` of closure function ``entry`` (unit-qualified when the label is shared)."""
    global _collide
    if _collide is None:
        sp = _prefer_sep()
        _collide = names.find_collisions(((ea, _fname(ea)) for ea in closure_map()), sp, _in_user_unit)
    raw = _fname(entry)
    sp = _prefer_sep()
    unit = names.unit_of(raw, sp) if entry in _collide else None
    return names.env_struct_name(names.struct_label(raw, sp), unit or None)


def _ptr_type_of(f: Field) -> str:
    """C type of an environment word: the struct of the closure stored there when known."""
    if f.mod and types.type_exists(f.mod):
        return f"{f.mod} *"
    if not f.closure:
        return VALUE_TYPE
    if len(f.targets) == 1:
        (t,) = f.targets
        ce = closure_map().get(t)
        if ce is not None and ce.has_env and t not in _building:
            nm = env_struct_for(t)
            if nm is not None:
                return f"{nm} *"
    return f"{CLOSURE_TYPE} *"


def _existing_names(tif: ida_typeinf.tinfo_t) -> list[str] | None:
    udt = ida_typeinf.udt_type_data_t()
    if not tif.get_udt_details(udt):
        return None
    return [m.name for m in udt]


def env_struct_for(entry: int) -> str | None:
    """Name of the (created if missing) environment struct for closure function ``entry``."""
    _check_db()
    if entry in _struct_names:
        return _struct_names[entry]
    if entry in _building:
        return None
    _building.add(entry)
    try:
        name = _ensure(entry)
    except Exception as exc:  # noqa: BLE001
        log.debug(f"env fields: struct for {log.fmt_ea(entry)} failed: {exc!r}")
        name = None
    finally:
        _building.discard(entry)
    if closure_map():
        _struct_names[entry] = name
    return name


def _ensure(entry: int) -> str | None:
    facts = env_facts(entry)
    if facts is None:
        return None
    if not (types.type_exists(CLOSINFO_TYPE) and types.type_exists(HEADER_TYPE)):
        return None  # base types are registered by Identify
    types.ensure_value_typedef()
    if not types.type_exists(CLOSURE_TYPE):
        types.declare(f"struct {CLOSURE_TYPE} {{ {VALUE_TYPE} code; {VALUE_TYPE} closinfo; }};")
    name = struct_name_of(entry)
    new_names = names.unique_names([f.name for f in facts.fields])
    existing = types.get_named_tinfo(name)
    if existing is not None:
        old = _existing_names(existing)
        n = len(facts.fields)
        if old is None or existing.get_size() != _expected_size(facts) or len(old) < n or n == 0:
            log.debug(f"env fields: {name} exists with another layout, not used")
            return None
        env_old = old[len(old) - n :]
        merged = [o if not names.is_generic(o) else nw for o, nw in zip(env_old, new_names, strict=True)]
        if merged == env_old and not _needs_module_types(existing, facts):
            return name  # up to date, or the names were changed by hand: keep
        new_names = names.unique_names(merged)
    sp = _prefer_sep()
    labels = [names.sanitize(names.label(_fname(e), sp)) for e in facts.siblings]
    labels += [""] * (len(facts.shape.arities) - len(labels))
    env = [(_ptr_type_of(f), nm) for f, nm in zip(facts.fields, new_names, strict=True)]
    decls = names.member_decls(
        facts.shape, facts.k, env, labels, closinfo_type=CLOSINFO_TYPE, header_type=HEADER_TYPE
    )
    if decls is None or not types.declare(f"struct {name} {{ {' '.join(d + ';' for d in decls)} }};"):
        return name if existing is not None else None
    _mark(name, f"{ENV_MARKER} of {_fname(entry)}: {len(facts.fields)} captured word(s)")
    return name


def _needs_module_types(existing: ida_typeinf.tinfo_t, facts: EnvFacts) -> bool:
    """S4: a member still typed ``value`` whose word is a functor argument with a known struct."""
    want = [f for f in facts.fields if f.mod and types.type_exists(f.mod)]
    if not want:
        return False
    udt = ida_typeinf.udt_type_data_t()
    if not existing.get_udt_details(udt):
        return False
    tail = list(udt)[len(udt) - len(facts.fields) :]
    return any(
        f.mod and types.type_exists(f.mod) and str(m.type) == VALUE_TYPE
        for f, m in zip(facts.fields, tail, strict=False)
    )


def _offset(facts: EnvFacts) -> int:
    offs = infer.fn_offsets(facts.shape)
    return offs[facts.k] * abi.WORD_SIZE if offs else 0


def _expected_size(facts: EnvFacts) -> int:
    return facts.shape.wosize * abi.WORD_SIZE - _offset(facts)


def _mark(tname: str, text: str) -> None:
    tif = types.get_named_tinfo(tname)
    if tif is None:
        return
    try:
        tif.set_type_cmt(text)
    except Exception as exc:  # noqa: BLE001
        log.debug(f"cannot set type comment on {tname}: {exc}")


# --------------------------------------------------------------------------- call relations


def _targets_of_origin(o: Origin, func_ea: int, flow: Flow, nargs: int) -> frozenset[int]:
    """Code entries a closure of origin ``o`` can be, restricted to full applications."""
    if o.kind is OK.ENVFIELD:
        facts = env_facts(func_ea)
        f = facts.field_at(o.a) if facts is not None else None
        cands = f.targets if f is not None else frozenset()
    elif o.kind is OK.ALLOC:
        hit = site_function(flow.sites, o)
        cands = frozenset({hit[0].funcs[hit[1]].entry}) if hit else frozenset()
    elif o.kind is OK.SYM:
        ents = _static_closure_entries(o.a)
        cands = frozenset(ents[:1]) if ents else frozenset()
    elif o.kind is OK.MEMSYM:
        code = _module_field_closure(o.a)
        cands = frozenset({code}) if code else frozenset()
    elif o.kind is OK.CALL:
        cands = (returned_closures(o.a) or frozenset()) if o.a else frozenset()
    else:
        return frozenset()
    cmap = closure_map()
    out = set()
    for t in cands:
        ce = cmap.get(t)
        want = 1 if ce is not None and ce.arity < 0 else abs(ce.arity) if ce is not None else -1
        if ce is not None and want == nargs and ida_funcs.get_func(t) is not None:
            out.add(t)
    return frozenset(out)


def call_targets(func_ea: int) -> dict[int, int]:
    """``call-site ea -> code entry`` of every closure call of the function whose callee is
    statically known (a single full-application target)."""
    _check_db()
    f = ida_funcs.get_func(func_ea)
    flow = flow_of(func_ea) if f is not None else None
    if flow is None:
        return {}
    out: dict[int, int] = {}
    for c in flow.calls:
        if c.nargs <= 0:
            continue
        t = _targets_of_origin(c.closure, f.start_ea, flow, c.nargs)
        if len(t) == 1:
            out[c.ea] = next(iter(t))
    return out


def _load_links() -> list[tuple[int, int]]:
    from src.modules import program

    return [(int(a), int(b)) for a, b in program.load_store().get(STORE_KEY, [])]


def _save_links(links: list[tuple[int, int]]) -> None:
    from src.modules import program

    store = dict(program.load_store())
    if links:
        store[STORE_KEY] = [[a, b] for a, b in sorted(links)]
    else:
        store.pop(STORE_KEY, None)
    program.save_store(store)


def link_closure_calls(funcs: list[int] | None = None) -> tuple[int, int]:
    """Add the code xrefs of :func:`call_targets` (and drop the ones that no longer hold).

    ``funcs`` limits the functions looked at (default: every function of a non-stdlib unit).
    Returns ``(added, removed)``. Idempotent.
    """
    _check_db()
    if funcs is None:
        funcs = _user_functions()
    old = set(_load_links())
    new: set[tuple[int, int]] = set()
    for fn in funcs:
        for ea, tgt in call_targets(fn).items():
            new.add((ea, tgt))
    keep = {l for l in old if not _in_funcs(l[0], funcs)} if funcs is not None else set()
    for a, b in sorted(old - new - keep):
        ida_xref.del_cref(a, b, False)
    added = 0
    for a, b in sorted(new):
        flags = ida_xref.fl_JN if _is_jump(a) else ida_xref.fl_CN
        if ida_xref.add_cref(a, b, flags | ida_xref.XREF_USER) and (a, b) not in old:
            added += 1
    _save_links(sorted(new | keep))
    return added, len(old - new - keep)


def _in_funcs(ea: int, funcs: list[int]) -> bool:
    f = ida_funcs.get_func(ea)
    return f is not None and f.start_ea in funcs


def _is_jump(ea: int) -> bool:
    return (ida_bytes.get_byte(ea) == 0xFF and ((ida_bytes.get_byte(ea + 1) >> 3) & 7) == 4) or (
        ida_bytes.get_byte(ea) in (0xEB, 0xE9)
    )


def unlink_closure_calls() -> int:
    """Remove every xref added by :func:`link_closure_calls`."""
    links = _load_links()
    for a, b in links:
        ida_xref.del_cref(a, b, False)
    _save_links([])
    return len(links)


def _user_functions() -> list[int]:
    from src.modules import program

    out: list[int] = []
    for u in program.get_program_model().units:
        if (u.is_stdlib and not u.is_startup) or u.code[0] >= u.code[1]:
            continue
        out.extend(idautils.Functions(u.code[0], u.code[1]))
    return sorted(set(out))


def link_closure_calls_safe() -> None:
    """Identify-All stage: never raises (xrefs are an extra, not a prerequisite)."""
    try:
        if closure_map():
            added, removed = link_closure_calls()
            log.info(f"closure xrefs: {added} added, {removed} removed")
    except Exception as exc:  # noqa: BLE001
        log.error(f"closure xrefs failed: {type(exc).__name__}: {exc}")


def link_closure_calls_action() -> None:
    """Action: add code xrefs for closure calls whose callee is statically known."""
    if not closure_map():
        log.warn("closure xrefs: run Identify All Units first (no closure map)")
        return
    added, removed = link_closure_calls()
    log.info(f"closure xrefs: {added} added, {removed} removed")


def unlink_closure_calls_action() -> None:
    log.info(f"closure xrefs: {unlink_closure_calls()} removed")


__all__ = [
    "EnvFacts", "Field", "call_targets", "closure_map", "env_facts", "env_struct_for", "flow_of",
    "forget", "link_closure_calls", "unlink_closure_calls",
]  # fmt: skip
