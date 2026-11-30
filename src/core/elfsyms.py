"""ELF64 dynamic symbol table read from loaded memory (pure, no IDA).

Why: IDA's ELF loader keeps ONE name per address. OCaml exports several global symbols at the
same address (``camlFoo.code_begin`` and the unit's first function ``camlFoo.add_274``), the
loader keeps ``code_begin`` and the other name is lost, although the ``.dynsym`` entry (which
survives ``strip``) is still in the file image mapped by the first ``PT_LOAD`` segment.
:func:`read_dynsym` recovers every entry from there: ELF header -> ``PT_DYNAMIC`` -> ``DT_SYMTAB``
/ ``DT_STRTAB`` / ``DT_GNU_HASH`` (symbol count). Ref: System V gABI (elf.h), glibc
``elf/dl-lookup.c`` (GNU hash table layout).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from src.core.errors import CamleonAnalysisError
from src.core.memory import MemoryReader

ELF_MAGIC = b"\x7fELF"
_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_PT_LOAD = 1
_PT_DYNAMIC = 2
_DT_NULL, _DT_HASH, _DT_STRTAB, _DT_SYMTAB, _DT_STRSZ, _DT_SYMENT = 0, 4, 5, 6, 10, 11
_DT_GNU_HASH = 0x6FFFFEF5
_SYM_SIZE = 24  # Elf64_Sym
_MAX_SYMS = 1 << 20  # sanity bound
_MAX_DYN = 4096
_MAX_PHDRS = 256


@dataclass(frozen=True, slots=True)
class DynSym:
    name: str
    value: int  # address in the loaded image (load bias applied)
    size: int
    info: int  # st_info (binding << 4 | type)
    shndx: int


def _u16(b: bytes, o: int) -> int:
    return struct.unpack_from("<H", b, o)[0]


def _u32(b: bytes, o: int) -> int:
    return struct.unpack_from("<I", b, o)[0]


def _u64(b: bytes, o: int) -> int:
    return struct.unpack_from("<Q", b, o)[0]


def _dynamic_entries(reader: MemoryReader, base: int, bias_ref: list[int]) -> dict[int, int] | None:
    """``{d_tag: d_val}`` of the ``PT_DYNAMIC`` segment; ``bias_ref[0]`` receives the load bias."""
    hdr = reader.bytes(base, 64)
    if hdr[:4] != ELF_MAGIC or hdr[4] != _ELFCLASS64 or hdr[5] != _ELFDATA2LSB:
        return None
    phoff, phentsize, phnum = _u64(hdr, 0x20), _u16(hdr, 0x36), _u16(hdr, 0x38)
    if phentsize < 56 or not 0 < phnum <= _MAX_PHDRS:
        return None
    raw = reader.bytes(base + phoff, phentsize * phnum)
    min_load: int | None = None
    dyn_vaddr: int | None = None
    for i in range(phnum):
        o = i * phentsize
        p_type, p_vaddr = _u32(raw, o), _u64(raw, o + 0x10)
        if p_type == _PT_LOAD:
            min_load = p_vaddr if min_load is None else min(min_load, p_vaddr)
        elif p_type == _PT_DYNAMIC and dyn_vaddr is None:
            dyn_vaddr = p_vaddr
    if min_load is None or dyn_vaddr is None:
        return None
    bias = base - min_load  # ET_EXEC: header at the first PT_LOAD vaddr (bias 0); PIE: image base
    bias_ref[0] = bias
    out: dict[int, int] = {}
    ea = dyn_vaddr + bias
    for _ in range(_MAX_DYN):
        tag, val = struct.unpack("<QQ", reader.bytes(ea, 16))
        if tag == _DT_NULL:
            break
        out.setdefault(tag, val)
        ea += 16
    return out


def _gnu_hash_symcount(reader: MemoryReader, ea: int) -> int | None:
    """Number of dynsym entries from a ``DT_GNU_HASH`` table (None if malformed)."""
    head = reader.bytes(ea, 16)
    nbuckets, symoffset, bloom_size = struct.unpack_from("<III", head, 0)
    if nbuckets == 0 or nbuckets > _MAX_SYMS or bloom_size > _MAX_SYMS:
        return None
    buckets_ea = ea + 16 + bloom_size * 8
    buckets = struct.unpack(f"<{nbuckets}I", reader.bytes(buckets_ea, 4 * nbuckets))
    last = max(buckets)
    if last < symoffset:
        return symoffset
    chains_ea = buckets_ea + 4 * nbuckets
    i = last
    for _ in range(_MAX_SYMS):  # walk the last bucket's chain to its end marker (low bit set)
        if _u32(reader.bytes(chains_ea + 4 * (i - symoffset), 4), 0) & 1:
            return i + 1
        i += 1
    return None


def read_dynsym(reader: MemoryReader, base: int) -> list[DynSym]:
    """All defined entries of the dynamic symbol table of the ELF image whose header is at ``base``.

    Returns ``[]`` for anything that is not a readable little-endian ELF64 with ``.dynsym``
    (e.g. a Mach-O binary): callers fall back to other sources. Never raises.
    """
    try:
        return _read_dynsym(reader, base)
    except (CamleonAnalysisError, struct.error, ValueError, IndexError):
        return []


def _read_dynsym(reader: MemoryReader, base: int) -> list[DynSym]:
    bias_ref = [0]
    dyn = _dynamic_entries(reader, base, bias_ref)
    if not dyn or _DT_SYMTAB not in dyn or _DT_STRTAB not in dyn or _DT_STRSZ not in dyn:
        return []
    bias = bias_ref[0]
    symtab, strtab, strsz = dyn[_DT_SYMTAB] + bias, dyn[_DT_STRTAB] + bias, dyn[_DT_STRSZ]
    if dyn.get(_DT_SYMENT, _SYM_SIZE) != _SYM_SIZE:
        return []
    count: int | None = None
    if _DT_GNU_HASH in dyn:
        count = _gnu_hash_symcount(reader, dyn[_DT_GNU_HASH] + bias)
    elif _DT_HASH in dyn:  # classic table: nchain == number of symbols
        count = _u32(reader.bytes(dyn[_DT_HASH] + bias + 4, 4), 0)
    if count is None:  # the string table conventionally follows the symbol table
        count = max(0, (strtab - symtab) // _SYM_SIZE)
    if not 0 < count <= _MAX_SYMS or not 0 < strsz <= (1 << 26):
        return []
    syms = reader.bytes(symtab, count * _SYM_SIZE)
    strs = reader.bytes(strtab, strsz)
    out: list[DynSym] = []
    for i in range(count):
        st_name, st_info, _other, shndx, value, size = struct.unpack_from(
            "<IBBHQQ", syms, i * _SYM_SIZE
        )
        if shndx == 0 or value == 0 or st_name == 0 or st_name >= strsz:
            continue  # undefined (imports), absolute zero, unnamed
        end = strs.find(b"\0", st_name)
        if end < 0:
            continue
        out.append(
            DynSym(strs[st_name:end].decode("utf-8", "replace"), value + bias, size, st_info, shndx)
        )
    return out


def names_by_address(syms: list[DynSym]) -> dict[int, list[str]]:
    """``address -> names`` (table order) for entries that share an address with another one."""
    by: dict[int, list[str]] = {}
    for s in syms:
        by.setdefault(s.value, [])
        if s.name not in by[s.value]:
            by[s.value].append(s.name)
    return {a: n for a, n in by.items() if len(n) > 1}
