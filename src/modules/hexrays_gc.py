"""Clean OCaml decompilation: hide GC/stack plumbing, expose ``try``/``with`` (WP4.4).

A ``Hexrays_Hooks`` subclass that edits Hex-Rays *microcode* right after generation
(``hxe_microcode``, maturity MMAT_GENERATED, before the CFG is built) so the optimiser and the
structurer see ordinary code. What the pass does, driven by the pure ``RewritePlan`` of
``src.core.gcblocks`` (which in turn comes from the WP4.1 pattern catalog):

* allocation: the ``cmp r15,[r14+young_limit]; jb gc`` pair is dropped (the ``caml_call_gc`` tail
  becomes unreachable and vanishes); one ``k = CAML_ALLOC(wosize, tag)`` per block (kernel register) just before the first
  instruction that gives a register that block's pointer, the header stores are dropped and
  every instruction that makes a register point to a block (``lea rbx,[r15+8]``, ``add rax,24``...)
  becomes ``reg = k`` -- so no ``r15``-derived pointer is ever read (N10); a sequence that cannot
  be rewritten completely is left as the machine wrote it. ``call caml_alloc1/2/3`` become
  ``r15 -= N`` first, ``call caml_allocN`` is dropped. The helper calls are created with a plain
  ``__int64`` return type and get their real one in ``prealloc`` (a dead call that is deleted
  with a ``value *`` return type leaks a type, N9).
* polls and the stack check (``lea r10,[rsp-K]; cmp ..; jb ovf``) are dropped.
* ``try``: ``lea r11,h; push r11; push [r14+exn]; mov [r14+exn],rsp`` becomes
  ``t = CAML_TRY_BEGIN(); if (t != 0) goto handler``, and the matching pop becomes
  ``CAML_TRY_END()``. The handler block (which Hex-Rays never reaches: it is only entered through
  ``r14->exn_handler``) is forced reachable in ``hxe_prolog`` and starts with ``rax = t``
  (the exception). Read it as ``setjmp``: ``CAML_TRY_BEGIN()`` returns 0 for the body and the
  exception value when the handler is entered.
* ``raise_notrace`` (``mov rsp,[r14+exn]; pop [r14+exn]; pop r11; jmp r11``) becomes
  ``t = rax; goto handler`` when a ``try`` of the same function encloses it (CFG analysis,
  ``raise_targets``), otherwise the noreturn ``CAML_RAISE_NOTRACE(rax)``.

Switch with ``install()`` / ``uninstall()``; the user choice is persisted per IDB under the store
key ``"hexrays_gc"`` and ``restore_from_store()`` re-installs it on the next open.
"""

from __future__ import annotations

from collections import defaultdict

import traceback

import ida_funcs
import ida_hexrays
import ida_idp
import ida_typeinf

from src.core import abi
from src.core.gcblocks import (
    H_ALLOC,
    H_RAISE_NOTRACE,
    H_TRY_BEGIN,
    H_TRY_END,
    RewritePlan,
    blocks_from_insns,
    describe_plan,
    make_plan,
)
from src.core.patterns import Kind, find_all
from src.ida import hxorder
from src.ida import insn as ida_insn
from src.ida import log
from src.modules.program import load_store, save_store
from src.modules.symbol import detect_idb_profile

STORE_KEY = "hexrays_gc"

_hooks: _GcHooks | None = None
# Debug aid: restrict the rewrite steps (tests/exploration only).
STEPS: frozenset[str] = frozenset({"allocs", "gotos", "tries", "raises", "nop", "split", "late", "heads"})


# --------------------------------------------------------------------------- planning


def plan_function(func_ea: int, profile: abi.Profile | None = None) -> RewritePlan:
    """The rewrite plan of the function at ``func_ea`` (reads the IDB only)."""
    insns, names = ida_insn.decode_with_names(func_ea)
    matches = find_all(insns, profile or detect_idb_profile(), names)
    handlers = [m.params["handler"] for m in matches if m.kind is Kind.TRY_PUSH]
    blocks = blocks_from_insns(insns, handlers)
    return make_plan(insns, matches, blocks)


# --------------------------------------------------------------------------- microcode helpers


def _mreg(name: str) -> int:
    return ida_hexrays.reg2mreg(ida_idp.str2reg(name))


def _value_tinfo(ptr: bool) -> ida_typeinf.tinfo_t:
    tif = ida_typeinf.tinfo_t()
    decl = "value *;" if ptr else "value;"
    if ida_typeinf.parse_decl(tif, None, decl, ida_typeinf.PT_SIL) is None:
        tif = ida_typeinf.tinfo_t(ida_typeinf.BT_INT64)
    return tif


def _plain_tinfo() -> ida_typeinf.tinfo_t:
    return ida_typeinf.tinfo_t(ida_typeinf.BT_INT64)


def _late_ret_types() -> dict[str, ida_typeinf.tinfo_t]:
    """Real return type of every helper whose call is created with a plain ``__int64`` one."""
    return {H_ALLOC: _value_tinfo(True), H_TRY_BEGIN: _value_tinfo(False)}


def _number_arg(value: int, size: int = 8) -> ida_hexrays.mcallarg_t:
    ca = ida_hexrays.mcallarg_t()
    ca.make_number(value, size)
    ca.type = ida_typeinf.tinfo_t(ida_typeinf.BT_INT64 if size == 8 else ida_typeinf.BT_INT32)
    return ca


def _reg_arg(mreg: int, size: int = 8) -> ida_hexrays.mcallarg_t:
    ca = ida_hexrays.mcallarg_t()
    ca.make_reg(mreg, size)
    ca.type = _value_tinfo(False)
    return ca


def _reg_mop(mreg: int, size: int = 8) -> ida_hexrays.mop_t:
    m = ida_hexrays.mop_t()
    m.make_reg(mreg, size)
    return m


def _helper_call(
    mba: ida_hexrays.mba_t,
    ea: int,
    name: str,
    args: list[ida_hexrays.mcallarg_t],
    ret: ida_typeinf.tinfo_t | None = None,
    out: ida_hexrays.mop_t | None = None,
    noret: bool = False,
) -> ida_hexrays.minsn_t | None:
    cargs = ida_hexrays.mcallargs_t()
    for a in args:
        cargs.push_back(a)
    if ret is None:
        ret = ida_typeinf.tinfo_t(ida_typeinf.BT_VOID)
    ins = mba.create_helper_call(ea, name, ret, cargs, out)
    if ins is None:
        return None
    if noret:
        call = ins if ins.opcode == ida_hexrays.m_call else ins.find_call(False)
        if call is not None and call.d.t == ida_hexrays.mop_f:
            call.d.f.flags |= ida_hexrays.FCI_NORET
    return ins


class _Rewriter:
    """Applies one :class:`RewritePlan` to one ``mba_t`` (MMAT_GENERATED, before build_graph)."""

    def __init__(self, mba: ida_hexrays.mba_t, plan: RewritePlan) -> None:
        self.mba = mba
        self.plan = plan
        # ea -> [(block, minsn)] for every micro-instruction produced by that machine instruction
        self.by_ea: dict[int, list[tuple[ida_hexrays.mblock_t, ida_hexrays.minsn_t]]] = (
            defaultdict(list)
        )
        for i in range(mba.qty):
            blk = mba.get_mblock(i)
            m = blk.head
            while m is not None:
                self.by_ea[m.ea].append((blk, m))
                m = m.next
        self.kreg: dict[int, int] = {}  # handler ea -> kernel register carrying the exception
        self.splits: list = []  # (ea, call insn, block, kreg, handler) of CAML_TRY_BEGIN sites
        self.branches: list = []  # same, after the split: jump to the handler is added last
        self.gotos_to_handler: list[tuple[int, int]] = []
        self.keep: set[int] = set()  # machine instructions that must not be dropped after all

    # -- primitives --------------------------------------------------------------------------

    def _last(self, ea: int):
        lst = self.by_ea.get(ea)
        return lst[-1] if lst else None

    def _insert_after(self, ea: int, ins: ida_hexrays.minsn_t) -> ida_hexrays.mblock_t | None:
        """Insert ``ins`` after the last micro-instruction of machine instruction ``ea``."""
        last = self._last(ea)
        if last is None:
            return None
        blk, m = last
        blk.insert_into_block(ins, m)
        ins.thisown = False
        return blk

    def _nop_all(self) -> None:
        for ea in self.plan.delete - self.keep:
            for blk, m in self.by_ea.get(ea, ()):
                blk.make_nop(m)

    def _insert_before(self, ea: int, ins: ida_hexrays.minsn_t) -> bool:
        """Insert ``ins`` before the first micro-instruction of machine instruction ``ea``."""
        lst = self.by_ea.get(ea)
        if not lst:
            return False
        blk, m = lst[0]
        blk.insert_into_block(ins, m.prev)
        ins.thisown = False
        return True

    # -- rewrites ----------------------------------------------------------------------------

    def allocs(self) -> None:
        """``k_i = CAML_ALLOC(wosize, tag)`` per block before its first pointer definition, then
        every instruction that makes a register point to block i (``AllocDef``) copies ``k_i``."""
        r15 = _mreg(abi.ALLOC_PTR_REG)
        block_k: dict[int, int] = {}  # header store ea -> kernel register of the block pointer
        for a in self.plan.allocs:
            kr = self.mba.alloc_kreg(8)
            ins = _helper_call(
                self.mba, a.entry_ea, H_ALLOC, [_number_arg(a.wosize), _number_arg(a.tag)],
                _plain_tinfo(), _reg_mop(kr),
            )  # fmt: skip
            if ins is not None and self._insert_before(a.entry_ea, ins):
                block_k[a.ea] = kr
        for d in self.plan.alloc_defs:
            kr = block_k.get(d.block_ea)
            if kr is None:
                self.keep.add(d.ea)  # its helper could not be placed: leave the original
                continue
            mv = ida_hexrays.minsn_t(d.ea)
            mv.opcode = ida_hexrays.m_mov
            mv.l.make_reg(kr, 8)
            mv.d.make_reg(_mreg(d.reg), 8)
            self._insert_after(d.ea, mv)
        for call_ea, nbytes in self.plan.alloc_subs:
            ins = ida_hexrays.minsn_t(call_ea)
            ins.opcode = ida_hexrays.m_sub
            ins.l.make_reg(r15, 8)
            ins.r.make_number(nbytes, 8)
            ins.d.make_reg(r15, 8)
            self._insert_after(call_ea, ins)

    def gotos(self) -> None:
        for ea in self.plan.to_goto:
            for _, m in self.by_ea.get(ea, ()):
                if m.opcode == ida_hexrays.m_jcnd or ida_hexrays.is_mcode_jcond(m.opcode):
                    m.l.assign(m.d)  # at MMAT_GENERATED branch targets are addresses (mop_v)
                    m.opcode = ida_hexrays.m_goto
                    m.r.erase()
                    m.d.erase()

    def tries(self) -> None:
        """TRY_PUSH -> ``t = CAML_TRY_BEGIN(); if (t) goto handler`` (edge added in ``late``)."""
        for t in self.plan.tries:
            kr = self.kreg.get(t.handler)
            if kr is None:
                kr = self.kreg[t.handler] = self.mba.alloc_kreg(8)
            ins = _helper_call(
                self.mba, t.last_ea, H_TRY_BEGIN, [], _plain_tinfo(), _reg_mop(kr)
            )
            if ins is None:
                continue
            blk = self._insert_after(t.last_ea, ins)
            if blk is not None:
                self.splits.append((t.last_ea, ins, blk, kr, t.handler))
        for _first, last in self.plan.try_ends:
            ins = _helper_call(self.mba, last, H_TRY_END, [])
            if ins is not None:
                self._insert_after(last, ins)

    def raises(self) -> None:
        rax = _mreg("rax")
        for r in self.plan.raises:
            if r.handler is not None and r.handler in self.kreg:
                mv = ida_hexrays.minsn_t(r.last_ea)
                mv.opcode = ida_hexrays.m_mov
                mv.l.make_reg(rax, 8)
                mv.d.make_reg(self.kreg[r.handler], 8)
                if self._insert_after(r.last_ea, mv) is not None:
                    self.gotos_to_handler.append((r.last_ea, r.handler))
            else:
                ins = _helper_call(
                    self.mba, r.last_ea, H_RAISE_NOTRACE, [_reg_arg(rax)], None, None, noret=True
                )
                if ins is not None:
                    self._insert_after(r.last_ea, ins)

    # -- structural edits (after every plain insertion, so block ownership is unambiguous) ----

    def _split_and_branch(self) -> None:
        # Lowest address first. A split moves the instructions *after* the split point into a new
        # block; a later ``try`` of the same block (nested ``try``: two pushes back to back) moved
        # with them, so its recorded block must follow (it used to keep the old block, which made
        # the ``if (t) goto handler`` land in the wrong place: INTERR 50864 on nested try).
        splits = [list(x) for x in sorted(self.splits, key=lambda x: x[0])]
        for k, (ea, ins, blk, kr, handler) in enumerate(splits):
            if ins.next is not None:
                nb = self._split_after(blk, ins)
                for later in splits[k + 1 :]:
                    if later[2] is blk:
                        later[2] = nb
            self.branches.append((blk, ea, kr, handler))

    def _split_after(self, blk: ida_hexrays.mblock_t, ins: ida_hexrays.minsn_t) -> ida_hexrays.mblock_t:
        """Move everything after ``ins`` into a new block that follows ``blk`` (returned)."""
        first = ins.next
        nb = self.mba.insert_block(blk.serial + 1)
        nb.start, nb.end = first.ea, blk.end
        blk.end = first.ea
        nb.flags = blk.flags & ~ida_hexrays.MBL_FAKE
        m = first
        while m is not None:
            nxt = m.next
            blk.remove_from_block(m)
            nb.insert_into_block(m, nb.tail)
            m.thisown = False
            m = nxt
        nb.mark_lists_dirty()
        blk.mark_lists_dirty()
        return nb

    def _block_with_ea(self, ea: int) -> ida_hexrays.mblock_t | None:
        for i in range(self.mba.qty):
            b = self.mba.get_mblock(i)
            m = b.head
            while m is not None:
                if m.ea == ea:
                    return b
                m = m.next
        return None

    def _block_starting_at(self, ea: int) -> ida_hexrays.mblock_t | None:
        for i in range(1, self.mba.qty - 1):  # skip the fake entry and the STOP block
            b = self.mba.get_mblock(i)
            if b.start == ea:
                return b
        return None

    def _template_jcnd(self):
        for i in range(self.mba.qty):
            m = self.mba.get_mblock(i).head
            while m is not None:
                if m.opcode == ida_hexrays.m_jcnd:
                    return m
                m = m.next
        return None

    def _late(self) -> None:
        for blk, ea, kr, handler in self.branches:
            hb = self._block_starting_at(handler)
            if hb is None:
                continue
            flag = self.mba.alloc_kreg(1, False)
            c = ida_hexrays.minsn_t(ea)  # flag = (t != 0)
            c.opcode = ida_hexrays.m_setnz
            c.l.make_reg(kr, 8)
            c.r.make_number(0, 8)
            c.d.make_reg(flag, 1)
            blk.insert_into_block(c, blk.tail)
            c.thisown = False
            tmpl = self._template_jcnd()
            j = ida_hexrays.minsn_t(tmpl) if tmpl is not None else ida_hexrays.minsn_t(ea)
            j.setaddr(ea)
            j.opcode = ida_hexrays.m_jcnd
            j.l.make_reg(flag, 1)
            j.d.make_gvar(handler)
            blk.insert_into_block(j, blk.tail)
            j.thisown = False
        for ea, handler in self.gotos_to_handler:
            hb = self._block_starting_at(handler)
            blk = self._block_with_ea(ea)
            if hb is None or blk is None:
                continue
            g = ida_hexrays.minsn_t(ea)
            g.opcode = ida_hexrays.m_goto
            g.l.make_gvar(handler)
            blk.insert_into_block(g, blk.tail)
            g.thisown = False

    def _handler_heads(self) -> None:
        rax = _mreg("rax")
        for handler, kr in self.kreg.items():
            hb = self._block_starting_at(handler)
            if hb is None:
                continue
            mv = ida_hexrays.minsn_t(handler)
            mv.opcode = ida_hexrays.m_mov
            mv.l.make_reg(kr, 8)
            mv.d.make_reg(rax, 8)
            hb.insert_into_block(mv, None)
            mv.thisown = False

    def run(self) -> None:
        on = STEPS
        if "allocs" in on:
            self.allocs()
        if "gotos" in on:
            self.gotos()
        if "tries" in on:
            self.tries()
        if "raises" in on:
            self.raises()
        if "nop" in on:
            self._nop_all()
        if "split" in on:
            self._split_and_branch()
        if "late" in on:
            self._late()
        if "heads" in on:
            self._handler_heads()


# --------------------------------------------------------------------------- hooks


class _GcHooks(ida_hexrays.Hexrays_Hooks):
    def __init__(self) -> None:
        super().__init__()
        self._plans: dict[int, RewritePlan] = {}
        self._profile = detect_idb_profile()

    def _plan(self, mba: ida_hexrays.mba_t) -> RewritePlan | None:
        return self._plans.get(mba.entry_ea)

    def prolog(self, mba, fc, reachable_blocks, decomp_flags):  # noqa: ANN001
        try:
            ea = mba.entry_ea
            if ida_funcs.get_func(ea) is None:
                return ida_hexrays.MERR_OK
            plan = plan_function(ea, self._profile)
            self._plans[ea] = plan
            if plan.handlers:
                _force_reachable(fc, reachable_blocks, plan.handlers)
        except Exception as exc:  # never break the decompiler
            log.error(f"clean decompilation (prolog) failed: {exc!r}")
        return ida_hexrays.MERR_OK

    def prealloc(self, mba):  # noqa: ANN001
        """Give the helper calls their real return types (``value *`` for ``CAML_ALLOC``).

        Doing it here and not in :func:`_helper_call` is what keeps IDA from leaking types: the
        optimiser deletes helper calls whose result is dead (an allocation nobody reads), and for
        a call created with a ``value``/``value *`` return type that deletion leaks a type
        reference ("Type info leak has been detected and fixed" on database close). A plain
        ``__int64`` does not leak, and after ``glbopt`` the dead calls are gone.
        """
        try:
            plan = self._plan(mba)
            if plan is not None and (plan.allocs or plan.tries):
                _retype_helper_calls(mba)
        except Exception as exc:  # never break the decompiler
            log.error(f"clean decompilation (prealloc) failed in {log.fmt_ea(mba.entry_ea)}: {exc!r}")
        return ida_hexrays.MERR_OK

    def microcode(self, mba):  # noqa: ANN001
        try:
            plan = self._plan(mba)
            if plan is not None and not plan.is_empty():
                _Rewriter(mba, plan).run()
        except Exception as exc:
            log.error(f"clean decompilation failed in {log.fmt_ea(mba.entry_ea)}: {exc!r}")
            log.debug(traceback.format_exc())
        return ida_hexrays.MERR_OK


def _retype_helper_calls(mba: ida_hexrays.mba_t) -> None:
    types = _late_ret_types()
    for i in range(mba.qty):
        m = mba.get_mblock(i).head
        while m is not None:
            call = m.find_call(True)
            if call is not None and call.l.t == ida_hexrays.mop_h:
                tif = types.get(call.l.helper)
                if tif is not None:
                    call.d.f.return_type = tif
            m = m.next


def _force_reachable(fc, reachable, handlers: frozenset[int]) -> None:  # noqa: ANN001
    """Mark the handler blocks (and everything reachable from them) as reachable."""
    n = fc.size()
    start_of = [fc[i].start_ea for i in range(n)]
    work = [i for i in range(n) if start_of[i] in handlers]
    seen: set[int] = set()
    while work:
        i = work.pop()
        if i in seen:
            continue
        seen.add(i)
        reachable.add(i)
        work.extend(fc.succ(i, k) for k in range(fc.nsucc(i)))


# --------------------------------------------------------------------------- public API


def _refresh() -> None:
    try:
        ida_hexrays.clear_cached_cfuncs()
    except Exception as exc:  # best effort
        log.debug(f"clear_cached_cfuncs failed: {exc}")


def is_installed() -> bool:
    return _hooks is not None


def install(persist: bool = True) -> bool:
    """Enable the clean view. Returns ``True`` when it is active afterwards."""
    global _hooks
    if _hooks is not None:
        return True
    if not ida_hexrays.init_hexrays_plugin():
        log.error("Hex-Rays decompiler not available; clean decompilation disabled")
        return False
    h = _GcHooks()
    if not hxorder.attach("clean", h):
        log.error("cannot install the Hex-Rays hooks")
        return False
    _hooks = h
    if persist:
        _save_enabled(True)
    _refresh()
    return True


def uninstall(persist: bool = True) -> None:
    """Disable the clean view (the decompiler output returns to the plain one)."""
    global _hooks
    if _hooks is not None:
        hxorder.detach("clean")
        _hooks = None
    if persist:
        _save_enabled(False)
    _refresh()


def _save_enabled(on: bool) -> None:
    save_store({**load_store(), STORE_KEY: {"enabled": on}})


def stored_enabled() -> bool:
    sec = load_store().get(STORE_KEY)
    return bool(isinstance(sec, dict) and sec.get("enabled"))


def restore_from_store() -> bool:
    """Re-install the hooks if the user left the clean view on (call at database open)."""
    if stored_enabled():
        return install(persist=False)
    return False


def toggle_clean_decompilation() -> None:
    """Action 'Toggle clean decompilation'."""
    try:
        if is_installed():
            uninstall()
            log.info("clean decompilation: off")
        elif install():
            log.info("clean decompilation: on (GC/stack plumbing hidden, try/with visible)")
        from src.ida import hexrays_views

        hexrays_views.refresh_all()
    except Exception as exc:  # never raise into IDA (contract C4)
        log.error(f"toggle clean decompilation failed: {exc!r}")


__all__ = [
    "describe_plan",
    "install",
    "is_installed",
    "plan_function",
    "restore_from_store",
    "stored_enabled",
    "toggle_clean_decompilation",
    "uninstall",
]
