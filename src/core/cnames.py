"""Identifiers IDA's C type parser rejects as a member or parameter name (Phase 2 / N13). Pure.

One source of truth for every declaration Camleon generates (module structs, environment structs,
runtime/C-primitive prototypes). The set below was probed with idalib 9.0 on a loaded database
(``struct s { __int64 NAME; }`` and ``void __fastcall f(__int64 NAME)`` through
``ida_typeinf.parse_decls`` / ``parse_decl``): C and C++ keywords the parser knows, the Microsoft
style modifiers (``near far huge flat interrupt``) and IDA's own sized-type names. Words such as
``this delete operator typename using namespace`` (``namespace`` fails, the others pass), ``old``
or ``value`` are accepted. ``restrict size_t wchar_t`` parse but are kept reserved because the
module structs already avoid them.
"""

from __future__ import annotations

# C/C++ keywords rejected as a member name by the IDA parser (probed, 9.0).
_KEYWORDS = (
    "asm auto bool break case catch char class const continue default do double else enum "
    "extern float for friend goto if inline int long mutable namespace new private protected "
    "public register return short signed sizeof static struct switch template throw try typedef "
    "union unsigned virtual void volatile while"
)
# Microsoft-style modifiers and IDA's pseudo types / calling conventions (probed, 9.0).
_IDA_WORDS = (
    "near far huge flat interrupt _BYTE _WORD _DWORD _QWORD _OWORD _TBYTE __int8 __int16 __int32 "
    "__int64 __int128 __cdecl __stdcall __fastcall __thiscall __usercall __userpurge __spoils "
    "__noreturn __pure __hidden __unaligned __far __near __huge __cppobj __ptr32 __ptr64 "
    "__attribute__ __declspec __interrupt __export __import __restrict __unused _Bool __shifted "
    "_UNKNOWN _BOOL1 _BOOL2 _BOOL4 _BOOL8"
)
# Parse fine but were already avoided by the module structs: keep the generated names stable.
_LEGACY = "restrict wchar_t size_t"

RESERVED = frozenset((_KEYWORDS + " " + _IDA_WORDS + " " + _LEGACY).split())


def safe_name(name: str) -> str:
    """``name`` itself, or ``name_`` when IDA's parser would reject it as a member/parameter."""
    return name + "_" if name in RESERVED else name


__all__ = ["RESERVED", "safe_name"]
