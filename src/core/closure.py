"""Closure block model/decoder. Ref: ABI doc section 4, cmm_helpers.ml, mlvalues.h."""

from __future__ import annotations

from dataclasses import dataclass

from src.core import abi
from src.core.closinfo import Closinfo, decode_closinfo
from src.core.errors import CamleonAnalysisError
from src.core.header import Header, read_header
from src.core.memory import MemoryReader


@dataclass(frozen=True, slots=True)
class ClosureFn:
    """One function entry: offset 0, or right after an infix header."""

    offset_words: int
    code: int
    closinfo: Closinfo
    full_app: int | None


@dataclass(frozen=True, slots=True)
class ClosureBlock:
    ea: int
    header: Header
    funcs: tuple[ClosureFn, ...]
    env_start_words: int
    env: tuple[int, ...]


def decode_closure(reader: MemoryReader, ea: int) -> ClosureBlock:
    """Decode the closure block whose first field is at ``ea`` (header at ``ea - 8``)."""
    ws = reader.word_size
    header = read_header(reader, ea)
    if header.tag != abi.Tag.CLOSURE:
        raise CamleonAnalysisError(ea, f"not a closure block (tag {header.tag})")
    wosize = header.wosize
    funcs: list[ClosureFn] = []
    env_start: int | None = None
    i = 0
    while True:
        if i + 2 > wosize:
            raise CamleonAnalysisError(ea, f"closure function at word {i} overruns block")
        code = reader.word(ea + i * ws)
        try:
            info = decode_closinfo(reader.word(ea + (i + 1) * ws))
        except CamleonAnalysisError as e:
            raise CamleonAnalysisError(ea, f"word {i + 1}: {e.reason}") from None
        nxt = i + 2
        full_app: int | None = None
        if info.has_full_app_field:
            if nxt >= wosize:
                raise CamleonAnalysisError(ea, f"missing full-application word at {nxt}")
            full_app = reader.word(ea + nxt * ws)
            nxt += 1
        funcs.append(ClosureFn(i, code, info, full_app))
        # closinfo startenv is relative to this function's start (mlvalues.h comment)
        this_env = i + info.startenv
        if env_start is None:
            env_start = this_env
            if env_start > wosize or env_start < nxt:
                raise CamleonAnalysisError(ea, f"bad startenv: env at word {env_start}")
        elif this_env != env_start:
            raise CamleonAnalysisError(
                ea, f"function at word {i} disagrees on env start ({this_env} != {env_start})"
            )
        if nxt >= env_start:
            break
        # next function is preceded by an infix header whose wosize = its word offset
        hdr = read_header(reader, ea + (nxt + 1) * ws)
        if hdr.tag != abi.Tag.INFIX or hdr.wosize != nxt + 1:
            raise CamleonAnalysisError(
                ea, f"expected infix header at word {nxt}, got tag {hdr.tag} wosize {hdr.wosize}"
            )
        i = nxt + 1
    env = tuple(reader.word(ea + k * ws) for k in range(env_start, wosize))
    return ClosureBlock(ea, header, tuple(funcs), env_start, env)


def entry_points(block: ClosureBlock) -> list[int]:
    """Real code addresses: full application pointer if present, else the code pointer."""
    return [f.full_app if f.full_app is not None else f.code for f in block.funcs]
