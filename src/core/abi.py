"""Single source of ABI truth for ocamlopt 5.x on x86-64.

Ref: docs/02-ocaml5-amd64-abi.md; every constant cites its OCaml source.
Import the module (``from src.core import abi``), not the values.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum

from src.core.errors import CamleonAnalysisError

# runtime/caml/mlvalues.h: sizeof(value) on amd64 (ABI doc section 1).
WORD_SIZE = 8
# runtime/caml/mlvalues.h: header is one word at ptr - 8 (ABI doc section 3).
HEADER_SIZE = 8

# runtime/caml/mlvalues.h HEADER_TAG_BITS / HEADER_COLOR_BITS / HEADER_WOSIZE_SHIFT
# (no reserved bits, default build; ABI doc section 3).
HEADER_TAG_BITS = 8
HEADER_TAG_SHIFT = 0
HEADER_TAG_MASK = (1 << HEADER_TAG_BITS) - 1
HEADER_COLOR_BITS = 2
HEADER_COLOR_SHIFT = 8
HEADER_COLOR_MASK = ((1 << HEADER_COLOR_BITS) - 1) << HEADER_COLOR_SHIFT
HEADER_WOSIZE_SHIFT = 10

# runtime/caml/shared_heap.h: NOT_MARKABLE = 3 << HEADER_COLOR_SHIFT (statically allocated).
COLOR_STATIC = 3

# runtime/caml/mlvalues.h Make_closinfo / Arity_closinfo / Start_env_closinfo (ABI doc section 4).
CLOSINFO_ARITY_SHIFT = 56
CLOSINFO_ARITY_BITS = 8
CLOSINFO_STARTENV_SHIFT = 1
CLOSINFO_STARTENV_BITS = 55  # ((info << 8) >> 9)
WORD_MASK = (1 << (8 * WORD_SIZE)) - 1


def word_bytes(word_size: int = WORD_SIZE) -> int:
    """Size in bytes of one value word."""
    return word_size


class Tag(IntEnum):
    """Special block tags. Ref: runtime/caml/mlvalues.h (ABI doc section 3)."""

    FORCING = 244
    CONT = 245
    LAZY = 246
    CLOSURE = 247
    OBJECT = 248
    INFIX = 249
    FORWARD = 250
    ABSTRACT = 251
    NO_SCAN = 251  # alias of ABSTRACT (No_scan_tag)
    STRING = 252
    DOUBLE = 253
    DOUBLE_ARRAY = 254
    CUSTOM = 255


# runtime/caml/mlvalues.h No_scan_tag
NO_SCAN_TAG = 251

# asmcomp/amd64/proc.ml: int_reg_name order for OCaml calling convention (ABI doc section 2).
INT_ARG_REGS: tuple[str, ...] = (
    "rax", "rbx", "rdi", "rsi", "rdx", "rcx", "r8", "r9", "r12", "r13",
)  # fmt: skip
# asmcomp/amd64/proc.ml: float args xmm0..xmm9 (separate counter).
FLOAT_ARG_REGS: tuple[str, ...] = tuple(f"xmm{i}" for i in range(10))
# asmcomp/amd64/proc.ml: return value register.
RETURN_REG = "rax"
# Part 2 / WP2.4 (append-only)
# asmcomp/amd64/proc.ml int_reg_name / float_reg_name: every allocatable register. All of them are
# destroyed by Icall_ind / Icall_imm (destroyed_at_oper = all_phys_regs); r14/r15 are reserved.
INT_ALLOC_REGS: tuple[str, ...] = INT_ARG_REGS + ("r10", "r11", "rbp")
FLOAT_ALLOC_REGS: tuple[str, ...] = tuple(f"xmm{i}" for i in range(16))

# asmcomp/amd64/proc.ml: r14 = Caml_state (domain state pointer).
DOMAIN_STATE_REG = "r14"
# asmcomp/amd64/proc.ml: r15 = minor-heap allocation pointer.
ALLOC_PTR_REG = "r15"


# runtime/caml/domain_state.h NUM_EXTRA_PARAMS: ``typedef value extra_params_area[64]``.
NUM_EXTRA_PARAMS = 64


class UnsupportedOCamlVersion(CamleonAnalysisError):
    """The binary was not produced by an OCaml 5.x ocamlopt (e.g. OCaml 4.x)."""


@dataclass(frozen=True, slots=True)
class DomainStateLayout:
    """Byte offsets in caml_domain_state. Ref: runtime/caml/domain_state.tbl (per version)."""

    young_limit: int
    young_ptr: int
    current_stack: int
    exn_handler: int
    action_pending: int
    c_stack: int
    gc_regs: int
    extra_params: int
    num_members: int

    def named_fields(self) -> tuple[tuple[str, int], ...]:
        """Known ``(member, byte offset)`` pairs sorted by offset (others are padding)."""
        pairs = (
            ("young_limit", self.young_limit),
            ("young_ptr", self.young_ptr),
            ("current_stack", self.current_stack),
            ("exn_handler", self.exn_handler),
            ("action_pending", self.action_pending),
            ("c_stack", self.c_stack),
            ("gc_regs", self.gc_regs),
            ("extra_params", self.extra_params),
        )
        return tuple(sorted(pairs, key=lambda p: p[1]))

    @property
    def size(self) -> int:
        """Total size: ``extra_params`` is the last member (domain_state.tbl)."""
        return self.extra_params + NUM_EXTRA_PARAMS * WORD_SIZE


@dataclass(frozen=True, slots=True)
class Profile:
    """Version-dependent ABI facts. Ref: ABI doc sections 6, 7, 12."""

    version: tuple[int, int, int]
    flambda: bool
    symbol_sep: str
    domain_state: DomainStateLayout
    word_size: int = WORD_SIZE
    # runtime/caml/config.h: Stack_ctx_words = (6 + 1) on 64-bit.
    stack_ctx_words: int = 7
    # runtime/caml/config.h: Stack_threshold_words = 32.
    stack_threshold_words: int = 32
    # False for OCaml 4.x (different domain state / stack / closure helpers): not analysed.
    supported: bool = True

    @property
    def name(self) -> str:
        if self.version[0] < 5:
            return f"{self.version[0]}.x (unsupported)" + ("+flambda" if self.flambda else "")
        base = ".".join(str(p) for p in self.version)
        return base + ("+flambda" if self.flambda else "")

    def arg_location(self, i: int) -> str | int:
        """0-based arg slot: register name, or domain-state byte offset for args 11+.

        Ref: asmcomp/amd64/proc.ml loc_arguments (extra args go to Domainstate extra_params).
        """
        if i < 0:
            raise ValueError(f"negative argument index {i}")
        if i < len(INT_ARG_REGS):
            return INT_ARG_REGS[i]
        return self.domain_state.extra_params + self.word_size * (i - len(INT_ARG_REGS))


def _ds(
    current_stack: int, exn_handler: int, action_pending: int, c_stack: int,
    gc_regs: int, extra_params: int, num_members: int,
) -> DomainStateLayout:  # fmt: skip
    # young_limit=0x00, young_ptr=0x08 in all versions (ABI doc section 7).
    return DomainStateLayout(
        0x00, 0x08, current_stack, exn_handler, action_pending, c_stack, gc_regs,
        extra_params, num_members,
    )  # fmt: skip


# ABI doc section 7 per-version table (from each switch's domain_state.tbl, checked in asm).
_DS_5_0 = _ds(0x20, 0x28, 0x30, 0x38, 0x50, 0x1D0, 59)
_DS_5_1 = _ds(0x28, 0x30, 0x38, 0x40, 0x58, 0x1C8, 58)
_DS_5_2 = _ds(0x28, 0x30, 0x38, 0x40, 0x58, 0x1D8, 60)
_DS_5_3 = _ds(0x28, 0x30, 0x38, 0x40, 0x58, 0x1E0, 61)
_DS_5_4 = _ds(0x28, 0x30, 0x38, 0x40, 0x58, 0x200, 65)
_DS_5_5 = _ds(0x28, 0x30, 0x38, 0x40, 0x58, 0x208, 66)

# Symbol separator: 5.0 uses "__", 5.1+ "." on Linux/ELF (ABI doc section 6).
PROFILES: dict[str, Profile] = {
    "5.0.0": Profile((5, 0, 0), False, "__", _DS_5_0),
    "5.1.1": Profile((5, 1, 1), False, ".", _DS_5_1),
    "5.2.1": Profile((5, 2, 1), False, ".", _DS_5_2),
    "5.3.0": Profile((5, 3, 0), False, ".", _DS_5_3),
    "5.4.0": Profile((5, 4, 0), False, ".", _DS_5_4),
    "5.5.2": Profile((5, 5, 2), False, ".", _DS_5_5),
}

DEFAULT_PROFILE = PROFILES["5.4.0"]

# OCaml 4.x placeholder: Caml_state is a different struct (no fibers: no current_stack/c_stack),
# so offsets are zeros and ``supported`` is False. Symbols use "__" (pre-5.1 mangling).
PROFILE_4X = Profile((4, 0, 0), False, "__", _ds(0, 0, 0, 0, 0, 0, 0), supported=False)


# C types of the domain-state members we name (domain_state.tbl); everything else is padding.
_DS_CTYPES: dict[str, tuple[str, int]] = {
    "young_limit": ("uint64_t", 8),  # atomic_uintnat
    "young_ptr": ("value *", 8),
    "current_stack": ("void *", 8),  # struct stack_info*
    "exn_handler": ("void *", 8),
    "action_pending": ("int64_t", 8),  # intnat
    "c_stack": ("void *", 8),  # struct c_stack_link*
    "gc_regs": ("value *", 8),
    "extra_params": ("value", NUM_EXTRA_PARAMS * WORD_SIZE),  # value[64]
}


def domain_state_members(layout: DomainStateLayout) -> list[tuple[int, str, str]]:
    """Ordered ``(offset, name, c_declaration)`` covering ``0 .. layout.size`` without gaps.

    Known members use their runtime types; unknown stretches become ``uint8_t _pad_<hexoff>[n]``.
    Pure data for the IDA ``caml_domain_state`` struct (src/modules/mltypes.py).
    """
    out: list[tuple[int, str, str]] = []
    pos = 0
    for name, off in layout.named_fields():
        if off > pos:
            out.append((pos, f"_pad_{pos:x}", f"uint8_t _pad_{pos:x}[{off - pos}]"))
        ctype, size = _DS_CTYPES[name]
        if name == "extra_params":
            decl = f"{ctype} {name}[{NUM_EXTRA_PARAMS}]"
        elif ctype.endswith("*"):
            decl = f"{ctype}{name}"
        else:
            decl = f"{ctype} {name}"
        out.append((off, name, decl))
        pos = off + size
    return out


def require_supported(profile: Profile) -> Profile:
    """Return ``profile`` or raise :class:`UnsupportedOCamlVersion` (OCaml 4.x)."""
    if not profile.supported:
        raise UnsupportedOCamlVersion(
            None,
            f"binary looks like OCaml {profile.version[0]}.x (OCaml 5 effect runtime symbols "
            "absent); Camleon supports OCaml 5.0-5.5 only",
        )
    return profile


def with_flambda(profile: Profile, flambda: bool = True) -> Profile:
    """Copy of ``profile`` with the flambda flag set (ABI doc section 12)."""
    return dataclasses.replace(profile, flambda=flambda)


# ABI doc section 6: first-column helpers ending in these are per-unit specials.
_DOT_UNIT_MARKERS = (".entry", ".code_begin", ".gc_roots", ".frametable", ".data_begin")
_UNDERSCORE_UNIT_MARKERS = (
    "__entry", "__code_begin", "__gc_roots", "__frametable", "__data_begin",
)  # fmt: skip
# Runtime symbols of the OCaml 5 effects / fiber machinery. They live in runtime/amd64.S
# (always linked from libasmrun, exported in .dynsym so they survive `strip`) in every 5.x
# [observed in all samples 5.0.0..5.5.2, stripped and not] and do not exist in OCaml 4.x,
# whose runtime has no effects. caml_alloc1/2/3/N, caml_raise_exn, caml_c_call and
# caml_call_gc exist in BOTH majors, so they say nothing about the version.
OCAML5_ONLY_SYMBOLS = frozenset({
    "caml_perform", "caml_reperform", "caml_resume", "caml_runstack",
    "caml_alloc_stack", "caml_free_stack", "caml_call_realloc_stack",
    "caml_rewrite_exception_stack", "caml_ml_domain_id", "caml_domain_is_multicore",
})  # fmt: skip
# Runtime/startup symbols present in every ocamlopt executable (4.x and 5.x): evidence that the
# symbol list covers the runtime, which makes the absence of OCAML5_ONLY_SYMBOLS meaningful.
OCAML_RUNTIME_PRESENT_SYMBOLS = frozenset({
    "caml_start_program", "caml_program", "caml_call_gc", "caml_c_call",
    "caml_globals", "caml_code_segments", "caml_data_segments", "caml_garbage_collection",
})  # fmt: skip
_FLAMBDA_CLOSURE_RE = re.compile(r"^caml[A-Z].*_\d+_closure$")


def detect_profile(
    symbol_names: Iterable[str], extra_params_offsets: Iterable[int] = ()
) -> Profile:
    """Guess the Profile from symbol names and observed ``[r14+off]`` arg offsets.

    Heuristic (ABI doc sections 6, 7, 12):
      * unit specials ``camlX.entry`` => 5.1+ ("."), ``camlX__entry`` => 5.0 ("__").
        flambda emits ``camlX__name_N`` aliases even with "." so only the unit
        specials (never the aliases) decide the separator.
      * flambda <=> any ``__set_of_closures_`` or ``camlX..._N_closure`` symbol.
      * among 5.1+ candidates (all if the separator is unknown) pick the version with the
        largest ``extra_params <= min(observed)``; offsets below every candidate or
        >= 512 bytes past it are ignored.
      * runtime symbols (``caml_start_program``...) present but none of
        ``OCAML5_ONLY_SYMBOLS`` (effects/fibers: ``caml_perform``, ``caml_runstack``, ...)
        and no "." unit special => OCaml 4.x: returns ``PROFILE_4X`` (``supported=False``);
        callers should use ``require_supported``. 4.x also mangles with "__", which is why
        it used to be misdetected as 5.0.0 (G1).
      * no evidence => 5.4.0.

    Limits: only the first 64 extra args are considered; observing only high offsets
    (e.g. just ``[r14+520]``) matches the *newest* version whose extra_params <= it,
    which can mislabel 5.4 (arg 12) as 5.5; use the lowest observed offset when possible.
    Minor versions with identical layout (e.g. 5.2.0 vs 5.2.1) are indistinguishable.
    """
    dot = underscore = False
    flambda = False
    has5 = runtime = False
    marked: str | None = None  # newest version whose marker symbols are present
    for s in symbol_names:
        if not s.startswith("caml"):
            continue
        ver = _MARKER_VERSION.get(s)
        if ver is not None and (marked is None or PROFILES[ver].version > PROFILES[marked].version):
            marked = ver
        if s in OCAML5_ONLY_SYMBOLS:
            has5 = True
        elif s in OCAML_RUNTIME_PRESENT_SYMBOLS:
            runtime = True
        if s.endswith(_DOT_UNIT_MARKERS):
            dot = True
        elif s.endswith(_UNDERSCORE_UNIT_MARKERS):
            underscore = True
        if "__set_of_closures_" in s or _FLAMBDA_CLOSURE_RE.match(s):
            flambda = True

    if runtime and not has5 and not dot:
        # runtime symbols visible but none of the OCaml 5 effect symbols: OCaml 4.x.
        # (a "." unit special is 5.1+-only mangling, so it overrides this evidence.)
        return with_flambda(PROFILE_4X, flambda) if flambda else PROFILE_4X

    if dot:
        sep: str | None = "."
    elif underscore:
        sep = "__"
    else:
        sep = None

    if sep == "__":
        base = PROFILES["5.0.0"]
    elif marked is not None:
        # exported runtime symbols introduced by that release (survive strip): positive
        # evidence, preferred over the extra_params guess (5.5 was detected as 5.4 before).
        base = PROFILES[marked]
    else:
        candidates = [p for p in PROFILES.values() if sep is None or p.symbol_sep == sep]
        observed = [int(o) for o in extra_params_offsets]
        chosen: Profile | None = None
        if observed:
            lo = min(observed)
            fits = [
                p
                for p in candidates
                if p.domain_state.extra_params <= lo < p.domain_state.extra_params + 64 * 8
            ]
            if fits:
                chosen = max(fits, key=lambda p: p.domain_state.extra_params)
        base = chosen or (DEFAULT_PROFILE if sep != "__" else PROFILES["5.0.0"])
    return with_flambda(base, flambda) if flambda else base


# Phase 2 (append-only): runtime symbols introduced by a release and kept by every later one,
# exported in .dynsym of every sample (stripped or not) [observed with `nm -D` on the s02
# samples of 5.0.0 .. 5.5.2; all are C primitives or core runtime functions, so always linked].
VERSION_MARKERS: dict[str, frozenset[str]] = {
    "5.1.1": frozenset({"caml_alloc_shr_reserved", "caml_custom_get_max_major",
                        "caml_intern_decompress_input"}),
    "5.2.1": frozenset({"caml_atomic_make_contended", "caml_channel_lock", "caml_channel_unlock"}),
    "5.3.0": frozenset({"caml_array_make", "caml_callback_res", "caml_array_create_float"}),
    "5.4.0": frozenset({"caml_atomic_fetch_add_field", "caml_atomic_exchange_field",
                        "caml_alloc_dummy_lazy"}),
    "5.5.2": frozenset({"caml_domain_count", "caml_current_stack_size", "caml_check_error_exn"}),
}
_MARKER_VERSION: dict[str, str] = {s: v for v, syms in VERSION_MARKERS.items() for s in syms}


# Part 4 / WP4.5 (append-only)
# runtime/caml/frame_descriptors.h: FRAME_DESCRIPTOR_DEBUG / _ALLOC / _FLAGS / FRAME_RETURN_TO_C
# (identical in 5.0.0 .. 5.5.2; 5.0/5.1 spell them as ``frame_size & 1`` / ``& 2`` / ``!= 0xFFFF``
# in runtime/frame_descriptors.c).
FRAME_FLAG_DEBUG = 1
FRAME_FLAG_ALLOC = 2
FRAME_FLAG_MASK = 3
FRAME_RETURN_TO_C = 0xFFFF
# First OCaml version with the 5.2+ debuginfo word packing (runtime/backtrace_nat.c
# ``caml_debuginfo_location``: fully/partially packed, name_and_loc_info). 5.0.0 and 5.1.1 pack
# ``line(20) start_chr(8) end_chr(10) file_offs(24) k n`` (asmcomp/emitaux.ml ``pack_info``).
FRAME_DEBUGINFO_PACKED_SINCE = (5, 2, 0)


def frame_debuginfo_legacy(profile: Profile) -> bool:
    """True when the frametable debuginfo words use the 5.0/5.1 packing (ABI doc section 9)."""
    return profile.version < FRAME_DEBUGINFO_PACKED_SINCE


# Phase 2 / S2 (append-only)
# Predefined exceptions: emitted by ocamlopt into the startup unit as the global data blocks
# ``caml_exn_<Name>`` = header (Object_tag, wosize 2) | pointer to the string "<Name>" | -(i+1)
# (asmcomp/cmm_helpers.ml ``predef_exception``; symbol from middle_end/compilenv.ml
# ``symbol_for_global`` for predef idents). Order = ``Runtimedef.builtin_exceptions`` (generated
# from the ``*_EXN`` comments of runtime/caml/fail.h), index ``i`` = id ``-(i+1)``. Identical in
# 5.0.0 .. 5.5.2. User code reaches them as ``&caml_exn_X`` or through the ``Stdlib`` re-exports
# (``exception Not_found = Not_found`` fields of ``camlStdlib``).
PREDEF_EXN_SYMBOL_PREFIX = "caml_exn_"
PREDEF_EXCEPTIONS: tuple[str, ...] = (
    "Out_of_memory", "Sys_error", "Failure", "Invalid_argument", "End_of_file",
    "Division_by_zero", "Not_found", "Match_failure", "Stack_overflow", "Sys_blocked_io",
    "Assert_failure", "Undefined_recursive_module",
)  # fmt: skip


# Phase 2 / S8 (append-only)
# Name of the IDA enum that carries the block tags (src/core/tags.py, src/modules/hexrays_tags.py).
TAG_ENUM_NAME = "ocaml_tag"
# runtime/caml/mlvalues.h: every ``#define X_tag n`` of the special tags, C spelling. ``Abstract_tag``
# and ``No_scan_tag`` share 251 (``No_scan_tag`` is the GC's "first tag that is not scanned"). The
# table is identical in 5.0.0, 5.1.1, 5.2.1, 5.3.0, 5.4.0+flambda and 5.5.2 [verified in each
# switch's lib/ocaml/caml/mlvalues.h]; ``Forcing_tag`` and ``Cont_tag`` exist since 5.0.
TAG_C_NAMES: tuple[tuple[str, int], ...] = (
    ("Forcing_tag", 244), ("Cont_tag", 245), ("Lazy_tag", 246), ("Closure_tag", 247),
    ("Object_tag", 248), ("Infix_tag", 249), ("Forward_tag", 250), ("Abstract_tag", 251),
    ("No_scan_tag", 251), ("String_tag", 252), ("Double_tag", 253), ("Double_array_tag", 254),
    ("Custom_tag", 255),
)  # fmt: skip
# runtime/caml/alloc.h, memory.h: allocators with a ``tag_t`` parameter -> index of that parameter
# (``caml_alloc_N(tag, v1 .. vN)`` and ``caml_atom(tag)`` take the tag first).
TAG_ALLOCATORS: dict[str, int] = {
    "caml_alloc": 1, "caml_alloc_small": 1, "caml_alloc_shr": 1, "caml_alloc_shr_noexc": 1,
    "caml_alloc_shr_check_gc": 1, "caml_alloc_shr_reserved": 1, "caml_alloc_shr_for_minor_gc": 1,
    "caml_alloc_mixed": 1,
    **{f"caml_alloc_{n}": 0 for n in range(1, 10)}, "caml_atom": 0,
}  # fmt: skip


# Phase 2 / N12 (append-only)
# x86-64 encodings of the ``call`` that precedes a frametable return address. ocamlopt emits
# ``call rel32`` (E8 + 4 bytes, asmcomp/amd64/emit.mlp ``I.call (rel ...)``) for direct calls and
# ``call *%reg`` (FF /2: 2 bytes, ``call rdi`` after caml_apply) / ``call *mem`` (3..8 bytes with
# REX, SIB, disp8/32) for closure calls. Observed (instruction ending at every non-return-to-C
# retaddr of ocamlc 5.1.1 and flambda ocamlopt 5.4.0): 5 bytes 43 734 / 69 369 times, 2 bytes
# 2 045 / 2 225 times, nothing else. The longer lengths are candidates, not observations: the
# decoder must still read a call of exactly that length. Order = most to least frequent.
CALL_REL32_LEN = 5
CALL_LEN_CANDIDATES = (5, 2, 3, 4, 6, 7, 8)


# Phase 2 / S3 (append-only)
# stdlib/obj.ml ``last_non_constant_constructor_tag`` (5.4.0 = 243; 244 = Forcing_tag, 245 = Cont_tag
# since 5.0): the tag of a non-constant constructor of a user variant is in 0 .. MAX_VARIANT_TAG,
# numbered in declaration order among the non-constant constructors only.
MAX_VARIANT_TAG = 243


# Phase 2 / S9 (append-only)
# runtime/caml/mlvalues.h: ``Val_false`` = Val_int(0), ``Val_true`` = Val_int(1), ``Val_unit`` =
# Val_int(0), ``Val_emptylist`` = Val_int(0), ``Val_none`` = Val_int(0) (tagged: 1 or 3). The value
# 1 is all of false / unit / [] / None / the int 0, so a name needs proof of the *type*.
VAL_FALSE, VAL_TRUE, VAL_UNIT, VAL_EMPTYLIST, VAL_NONE = 1, 3, 1, 1, 1
IMM_ENUM_NAME = "ocaml_imm"
IMM_C_NAMES: tuple[tuple[str, int], ...] = (
    ("Val_false", VAL_FALSE), ("Val_unit", VAL_UNIT), ("Val_emptylist", VAL_EMPTYLIST),
    ("Val_none", VAL_NONE), ("Val_true", VAL_TRUE),
)  # fmt: skip


# Phase 2 / S5 (append-only)
# Effects (fibers). A continuation is a ``Cont_tag`` block allocated by the *performer* and filled by
# ``caml_perform`` (runtime/amd64.S, observed in the 5.0.0 .. 5.5.2 samples): 5.0 / 5.1 hold one field
# (the performer's stack, ``Val_ptr``), 5.2 and later two (stack, then ``last_fiber``, field 1:
# ``stdlib/effect.ml`` ``cont_last_fiber = "%field1"``). ``caml_resume`` takes the last fiber in
# ``rsi`` only from 5.2 on (3 arguments before). ``caml_reperform`` takes it in ``rdi`` in every 5.x.
CONT_LAST_FIBER_FIELD = 1
FIRST_VERSION_WITH_LAST_FIBER: tuple[int, int, int] = (5, 2, 0)
# stdlib/effect.ml ``type ('a,'b) handler = {retc; exnc; effc}`` (Deep.match_with, Shallow.continue_with)
# and ``type 'a effect_handler = {effc}`` (Deep.try_with): the fields of the handler record, in order.
EFFECT_HANDLER_FIELDS: tuple[str, ...] = ("retc", "exnc", "effc")
TRY_HANDLER_FIELDS: tuple[str, ...] = ("effc",)


def cont_wosize(version: tuple[int, int, int]) -> int:
    """Fields of the continuation block ``caml_perform`` fills (1 before 5.2, 2 from 5.2)."""
    return 2 if version >= FIRST_VERSION_WITH_LAST_FIBER else 1


def resume_takes_last_fiber(version: tuple[int, int, int]) -> bool:
    """Does ``caml_resume`` read the continuation's last fiber (``rsi``)? Only from 5.2 on."""
    return version >= FIRST_VERSION_WITH_LAST_FIBER
