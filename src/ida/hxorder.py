"""One fixed order for every Camleon Hex-Rays pass (N16).

Hex-Rays calls the ``Hexrays_Hooks`` objects of an event in the order in which they were hooked
(the one hooked last runs first). Each view hooks itself when it is switched on, so the pipeline
used to depend on the history of the toggles: with the same views on, the int view found a tree
the field view had already rewritten (``Field(a0, 0) + a1 - 1`` instead of ``ml_add(...)``), the
match view and the int view spelled constants differently, and so on.

Every view now hands its hook object to :func:`attach` instead of calling ``hook()``. ``attach`` /
:func:`detach` re-hook every attached object, always in the order of :data:`CANONICAL`, which is the
order in which the reference flow (*Identify All Units*, then the *Readable* preset) installs them:
the output is a function of the set of views that are on, never of the order they were turned on in.
The hook objects are only unhooked and hooked again; no pass state is touched.
"""

from __future__ import annotations

from typing import Any

# Hook order, first hooked first. A key missing here goes after all the known ones, in attach order.
CANONICAL: tuple[str, ...] = (
    "cmts",  # N14: purge generated comments (CMAT_BUILT) before anything writes new ones
    "manual_literals",  # U2a: bind the user's selection on the final visible expression tree
    "payload",  # S9: String.length / Double_val / tag constants: runs last at CMAT_FINAL, on the final spelling
    "regs", "infer",  # Identify All Units
    # S5: before "ccall" and "exn" in the list = after them at a CMAT_FINAL (the later in the list, the earlier it
    # runs). It needs the C call view's direct ``caml_alloc_stack(retc, exnc, effc)`` (before that it is a
    # ``caml_c_call`` with the callee in the first argument), and it reads the final spelling of the tags / fields /
    # match / int / closure views for the constructor arguments it copies into ``PERFORM(Put(ml_add(v1, Val_long(1))))``. The
    # exception view runs before it: it only folds constructors it can raise, so ``caml_perform(Ask(..), k)`` is
    # an expression the effects view copes with either way.
    "effects",
    "ccall", "exn", "tags", "fields", "match",  # Identify All Units
    "clean", "int", "closure",  # Readable preset
)  # fmt: skip

_attached: dict[str, Any] = {}


def _rank(key: str) -> int:
    return CANONICAL.index(key) if key in CANONICAL else len(CANONICAL)


def _rehook() -> bool:
    """Unhook everything, hook again in canonical order. True when every hook was installed."""
    for hooks in _attached.values():
        hooks.unhook()
    ok = True
    for key in sorted(_attached, key=_rank):  # sorted() is stable: unknown keys keep attach order
        ok = bool(_attached[key].hook()) and ok
    return ok


def attach(key: str, hooks: Any) -> bool:
    """Register ``hooks`` under ``key`` (replacing, and unhooking, a previous object) and hook it."""
    old = _attached.pop(key, None)
    if old is not None and old is not hooks:
        old.unhook()
    _attached[key] = hooks
    ok = _rehook()
    if not ok:
        detach(key)
    return ok


def detach(key: str) -> None:
    """Unhook and forget the object registered under ``key`` (no-op when there is none)."""
    old = _attached.pop(key, None)
    if old is not None:
        old.unhook()


def attached() -> list[str]:
    """Keys in hooking order (for tests and diagnostics)."""
    return sorted(_attached, key=_rank)
