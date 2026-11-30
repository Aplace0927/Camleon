"""Closure info word. Ref: runtime/caml/mlvalues.h Make_closinfo (ABI doc section 4)."""

from __future__ import annotations

from dataclasses import dataclass

from src.core import abi
from src.core.errors import CamleonAnalysisError
from src.core.memory import signed


@dataclass(frozen=True, slots=True)
class Closinfo:
    arity: int  # signed int8; negative = tupled
    startenv: int  # words from this function's start to the environment

    @property
    def is_tupled(self) -> bool:
        return self.arity < 0

    @property
    def has_full_app_field(self) -> bool:
        # cmm_helpers.ml: arity 1 closures have no full-application word
        return self.arity != 1


def decode_closinfo(value: int) -> Closinfo:
    """Decode closinfo. Ref: mlvalues.h Arity_closinfo / Start_env_closinfo."""
    value &= abi.WORD_MASK
    if not value & 1:
        raise CamleonAnalysisError(None, f"closinfo 0x{value:X} has bit 0 clear")
    arity = signed(value >> abi.CLOSINFO_ARITY_SHIFT, abi.CLOSINFO_ARITY_BITS)
    startenv = ((value << 8) & abi.WORD_MASK) >> 9
    return Closinfo(arity, startenv)


def encode_closinfo(arity: int, startenv: int) -> int:
    """64-bit unsigned closinfo. Ref: mlvalues.h Make_closinfo."""
    return (
        ((arity << abi.CLOSINFO_ARITY_SHIFT) + (startenv << abi.CLOSINFO_STARTENV_SHIFT) + 1)
        & abi.WORD_MASK
    )
