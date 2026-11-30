"""OCaml immediates by meaning (Phase 2 / S9). Pure: no ``ida_*``.

``false``, ``()``, ``[]``, ``None`` and the int ``0`` are the same word (``1``); ``true`` and the int
``1`` are ``3``. A number is *named* (``Val_false``, ``Val_true``, ``Val_unit``) only where the type is
proven: the result of a runtime primitive known to return a bool / unit, or of an OCaml function whose
every return is such a result (:mod:`src.core.retkind`). Ref: runtime/caml/mlvalues.h (``Val_bool``,
``Val_unit``), the ``CAMLprim`` definitions named below.
"""

from __future__ import annotations

from enum import Enum

from src.core import abi, stdlib_kb


class Kind(Enum):
    """The OCaml type of a word that was proven (nothing else is claimed)."""

    BOOL = "bool"
    UNIT = "unit"


# Primitives that return ``Val_bool(..)`` / ``Val_true`` / ``Val_false`` [runtime/*.c of 5.4.0, read per name].
_CMP = ("equal", "notequal", "lessthan", "lessequal", "greaterthan", "greaterequal")
BOOL_PRIMS: frozenset[str] = frozenset(
    {f"caml_{c}" for c in _CMP}  # compare.c: ``Val_int(res == 0)`` ...
    | {f"caml_string_{c}" for c in _CMP}  # str.c
    | {f"caml_bytes_{c}" for c in _CMP}  # str.c
    | {f"caml_{c}_float" for c in ("eq", "neq", "lt", "le", "gt", "ge")}  # floats.c FLOAT_CMP
    | {
        "caml_signbit", "caml_signbit_float",  # floats.c
        "caml_backtrace_status",  # backtrace.c
        "caml_ml_runtime_warnings_enabled",  # gc_ctrl.c
        "caml_ml_is_binary_mode", "caml_ml_is_buffered",  # io.c
        "caml_atomic_cas", "caml_atomic_cas_field", "caml_domain_dls_compare_and_set",  # memory.c, domain.c
        "caml_ml_mutex_try_lock",  # sync.c
        "caml_sys_file_exists", "caml_sys_is_directory", "caml_sys_is_regular_file",  # sys.c
        "caml_sys_const_big_endian", "caml_sys_const_ostype_unix", "caml_sys_const_ostype_win32",
        "caml_sys_const_ostype_cygwin",
        "caml_obj_is_shared",  # obj.c
        "caml_ephe_check_key", "caml_ephe_check_data", "caml_weak_check",  # weak.c
        "caml_ml_runtime_events_are_active",  # runtime_events.c
    }
)  # fmt: skip

# Primitives that return ``Val_unit``.
UNIT_PRIMS: frozenset[str] = frozenset({
    "caml_ml_flush", "caml_ml_output", "caml_ml_output_bytes", "caml_ml_output_char", "caml_ml_output_int",
    "caml_ml_close_channel", "caml_ml_seek_out", "caml_ml_set_binary_mode", "caml_ml_set_buffered",
    "caml_ml_set_channel_name", "caml_blit_bytes", "caml_blit_string", "caml_fill_bytes",
    "caml_array_blit", "caml_array_fill", "caml_register_named_value",
})  # fmt: skip

# Primitives with a ``bool`` parameter (``Bool_val(mode)``, io.c): name -> parameter indexes.
BOOL_PARAMS: dict[str, tuple[int, ...]] = {"caml_ml_set_binary_mode": (1,), "caml_ml_set_buffered": (1,)}

# Primitives whose result is the tagged ``Val_int(-1 | 0 | 1)`` of a three-way comparison (compare.c, str.c, ints.c, floats.c).
INT_COMPARE_PRIMS: frozenset[str] = frozenset({
    "caml_compare", "caml_string_compare", "caml_bytes_compare", "caml_int_compare", "caml_float_compare",
    "caml_int32_compare", "caml_int64_compare", "caml_nativeint_compare",
})  # fmt: skip

# Callees that never return: a tail jump to them is not a return.
NORETURN_CALLEES: frozenset[str] = frozenset({
    "caml_raise_exn", "caml_raise_exception", "caml_raise", "caml_ml_array_bound_error",
    "caml_sys_exit", "caml_raise_with_arg", "caml_raise_zero_divide", "caml_raise_not_found",
    "caml_raise_out_of_memory", "caml_raise_sys_error", "caml_failwith", "caml_invalid_argument",
})  # fmt: skip


def prim_kind(name: str) -> Kind | None:
    """Kind of the result of the runtime primitive ``name`` (None: unknown or not a bool / unit)."""
    if name in BOOL_PRIMS:
        return Kind.BOOL
    if name in UNIT_PRIMS:
        return Kind.UNIT
    declared = stdlib_kb.prim_kind(name)  # S1: ``external f : .. -> bool = "caml_.."`` in the Stdlib interfaces
    return Kind(declared) if declared in ("bool", "unit") else None


def imm_members() -> tuple[tuple[str, int], ...]:
    """``(C name, value)`` of the ``ocaml_imm`` enum."""
    return abi.IMM_C_NAMES


def imm_name(kind: Kind, value: int) -> str | None:
    """``Val_false`` / ``Val_true`` for a bool, ``Val_unit`` for ``unit`` (None: not that kind's immediate)."""
    if kind is Kind.BOOL:
        return {abi.VAL_FALSE: "Val_false", abi.VAL_TRUE: "Val_true"}.get(value)
    return "Val_unit" if value == abi.VAL_UNIT else None


def imm_serial(name: str) -> int:
    """Index of ``name`` among the members that share its value (IDA enum *serial*)."""
    value = dict(imm_members())[name]
    same = [n for n, v in imm_members() if v == value]
    return same.index(name)


def tagged_constant(word: int, bits: int = 64) -> int | None:
    """``k`` when ``word`` is the immediate ``Val_long(k)`` (odd), as a signed number; None when it is even."""
    word &= (1 << bits) - 1
    if not word & 1:
        return None
    if word >> (bits - 1):
        word -= 1 << bits
    return (word - 1) // 2
