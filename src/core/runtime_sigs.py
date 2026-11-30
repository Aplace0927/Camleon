"""Prototype table for OCaml runtime / compiler-generated helpers (WP2.2). Pure: no ``ida_*``.

The table lives in ``config/runtime_sigs.toml``. An entry is either an exact symbol with a
literal IDA declaration, or a regex *family* whose declaration comes from a generator below
(``caml_applyN``, ``caml_curryN_K_app``...). Register contracts: runtime/amd64.S and
asmcomp/cmm_helpers.ml (OCaml 5.4.0); OCaml-to-OCaml argument registers come from
``src.core.abi`` via ``Profile.arg_location``.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from src.core import abi
from src.core.abi import DEFAULT_PROFILE, Profile
from src.core.proto import c_identifier

DEFAULT_TABLE_PATH = Path(__file__).resolve().parents[2] / "config" / "runtime_sigs.toml"

# x86-64 register names accepted in ``@<reg>`` / ``__spoils<...>``.
_REGS = frozenset(
    {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp"}
    | {f"r{i}" for i in range(8, 16)}
    | {f"xmm{i}" for i in range(16)}
)
_REG_AT = re.compile(r"@<(\w+)>")
_SPOILS = re.compile(r"__spoils<([^>]*)>")


class SigTableError(ValueError):
    """The signature table is malformed."""


@dataclass(frozen=True, slots=True)
class SigEntry:
    """One table row: exact ``name`` + ``decl``, or ``pattern`` + ``generator``."""

    ref: str
    name: str | None = None
    decl: str | None = None
    pattern: re.Pattern[str] | None = None
    generator: str | None = None
    noreturn: bool = False


@dataclass(frozen=True, slots=True)
class SigOverride:
    """A declaration for one exact symbol that replaces the table's for an OCaml version below ``below``
    (``caml_resume`` has no ``last_fiber`` before 5.2)."""

    name: str
    below: tuple[int, int, int]
    decl: str
    ref: str
    noreturn: bool = False


@dataclass(frozen=True, slots=True)
class ResolvedSig:
    """The declaration chosen for a concrete symbol name."""

    name: str
    decl: str
    noreturn: bool
    ref: str


# ---------------------------------------------------------------------------
# Generators for N-ary families. Ref: asmcomp/cmm_helpers.ml.
# ---------------------------------------------------------------------------


def _usercall(name: str, labels: list[str], profile: Profile) -> str:
    """OCaml-convention declaration: ``value`` params in ``INT_ARG_REGS`` order, result in rax.

    Parameters beyond the register file are not expressible (they live at
    ``Caml_state + extra_params``, see ``proto.ocaml_prototype``) and are dropped.
    """
    params: list[str] = []
    for i, label in enumerate(labels):
        loc = profile.arg_location(i)
        if isinstance(loc, str):
            params.append(f"value {label}@<{loc}>")
    return (
        f"value __usercall {c_identifier(name)}@<{abi.RETURN_REG}>({', '.join(params)});"
    )


def _apply(name: str, g: dict[str, int], profile: Profile) -> str:
    """caml_applyN(a1 .. aN, clos). Ref: cmm_helpers.ml apply_function."""
    n = g["n"]
    if n < 1:
        raise SigTableError(f"{name}: arity must be >= 1")
    return _usercall(name, [f"a{i}" for i in range(1, n + 1)] + ["clos"], profile)


def _curry(name: str, g: dict[str, int], profile: Profile) -> str:
    """caml_curryN(arg, clos). Ref: cmm_helpers.ml intermediate_curry_functions."""
    if g["n"] < 2:
        raise SigTableError(f"{name}: curry arity must be >= 2")
    return _usercall(name, ["arg", "clos"], profile)


def _curry_k(name: str, g: dict[str, int], profile: Profile) -> str:
    """caml_curryN_K(arg, clos), 1 <= K <= N-1. Ref: final_curry_function."""
    if g["n"] < 2 or not 1 <= g["k"] <= g["n"] - 1:
        raise SigTableError(f"{name}: need N >= 2 and 1 <= K <= N-1")
    return _usercall(name, ["arg", "clos"], profile)


def _curry_k_app(name: str, g: dict[str, int], profile: Profile) -> str:
    """caml_curryN_K_app(arg_{K+1} .. arg_N, clos), 1 <= K <= N-2. Ref: intermediate_curry_functions."""
    n, k = g["n"], g["k"]
    if n < 3 or not 1 <= k <= n - 2:
        raise SigTableError(f"{name}: need N >= 3 and 1 <= K <= N-2")
    return _usercall(name, [f"arg{i}" for i in range(k + 1, n + 1)] + ["clos"], profile)


def _tuplify(name: str, g: dict[str, int], profile: Profile) -> str:
    """caml_tuplifyN(arg, clos). Ref: cmm_helpers.ml tuplify_function."""
    if g["n"] < 2:
        raise SigTableError(f"{name}: tuplify arity must be >= 2")
    return _usercall(name, ["arg", "clos"], profile)


def _send(name: str, g: dict[str, int], profile: Profile) -> str:
    """caml_sendN(obj, tag, cache, a1 .. aN). Ref: cmm_helpers.ml send_function."""
    n = g["n"]
    if n < 0:
        raise SigTableError(f"{name}: send arity must be >= 0")
    return _usercall(name, ["obj", "tag", "cache"] + [f"a{i}" for i in range(1, n + 1)], profile)


GENERATORS: dict[str, Callable[[str, dict[str, int], Profile], str]] = {
    "apply": _apply,
    "curry": _curry,
    "curry_k": _curry_k,
    "curry_k_app": _curry_k_app,
    "tuplify": _tuplify,
    "send": _send,
}


# ---------------------------------------------------------------------------
# Loading / validation
# ---------------------------------------------------------------------------


def check_decl(decl: str, name: str, noreturn: bool) -> None:
    """Validate a literal declaration (register names, name present, noreturn consistent)."""
    if not decl.rstrip().endswith(";"):
        raise SigTableError(f"{name}: declaration must end with ';'")
    if not re.search(rf"\b{re.escape(name)}\b", decl):
        raise SigTableError(f"{name}: declaration does not mention the symbol name")
    for reg in _REG_AT.findall(decl):
        if reg not in _REGS:
            raise SigTableError(f"{name}: unknown register @<{reg}>")
    for group in _SPOILS.findall(decl):
        for reg in filter(None, (r.strip() for r in group.split(","))):
            if reg not in _REGS:
                raise SigTableError(f"{name}: unknown register {reg} in __spoils")
    if noreturn != ("__noreturn" in decl):
        raise SigTableError(f"{name}: 'noreturn' flag and '__noreturn' in decl disagree")


def parse_table(text: str) -> list[SigEntry]:
    """Parse and validate the TOML text. Raises ``SigTableError``."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise SigTableError(f"invalid TOML: {exc}") from exc
    rows = raw.get("sig")
    if not isinstance(rows, list) or not rows:
        raise SigTableError("no [[sig]] entries")
    entries: list[SigEntry] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        where = f"sig #{i + 1}"
        ref = row.get("ref")
        if not isinstance(ref, str) or not ref:
            raise SigTableError(f"{where}: missing 'ref' (source reference)")
        noreturn = bool(row.get("noreturn", False))
        name, pattern = row.get("name"), row.get("pattern")
        if (name is None) == (pattern is None):
            raise SigTableError(f"{where}: exactly one of 'name' / 'pattern' required")
        if name is not None:
            decl = row.get("decl")
            if not isinstance(decl, str):
                raise SigTableError(f"{name}: missing 'decl'")
            if name in seen:
                raise SigTableError(f"{name}: duplicate entry")
            seen.add(name)
            check_decl(decl, name, noreturn)
            entries.append(SigEntry(ref=ref, name=name, decl=decl, noreturn=noreturn))
            continue
        gen = row.get("generator")
        if gen not in GENERATORS:
            raise SigTableError(f"{pattern}: unknown generator {gen!r}")
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise SigTableError(f"{pattern}: bad regex: {exc}") from exc
        if noreturn:
            raise SigTableError(f"{pattern}: families cannot be noreturn")
        entries.append(SigEntry(ref=ref, pattern=rx, generator=gen))
    return entries


def parse_overrides(text: str) -> list[SigOverride]:
    """The optional ``[[override]]`` rows (Phase 2 / L1): ``name``, ``below = "5.2.0"``, ``decl``, ``ref``."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise SigTableError(f"invalid TOML: {exc}") from exc
    out: list[SigOverride] = []
    for i, row in enumerate(raw.get("override", [])):
        where = f"override #{i + 1}"
        name, decl, ref, below = row.get("name"), row.get("decl"), row.get("ref"), row.get("below")
        if not all(isinstance(x, str) and x for x in (name, decl, ref, below)):
            raise SigTableError(f"{where}: needs name, decl, ref and below")
        try:
            version = tuple(int(p) for p in below.split("."))
        except ValueError as exc:
            raise SigTableError(f"{name}: bad 'below' version {below!r}") from exc
        if len(version) != 3:
            raise SigTableError(f"{name}: 'below' must be major.minor.patch")
        noreturn = bool(row.get("noreturn", False))
        check_decl(decl, name, noreturn)
        out.append(SigOverride(name, version, decl, ref, noreturn))  # type: ignore[arg-type]
    return out


def load_overrides(path: Path | str | None = None) -> list[SigOverride]:
    p = Path(path) if path is not None else DEFAULT_TABLE_PATH
    return parse_overrides(p.read_text(encoding="utf-8"))


def load_table(path: Path | str | None = None) -> list[SigEntry]:
    """Load ``config/runtime_sigs.toml`` (or ``path``)."""
    p = Path(path) if path is not None else DEFAULT_TABLE_PATH
    return parse_table(p.read_text(encoding="utf-8"))


_PREFIXES = ("__imp_", "j_", ".")
_SUFFIXES = ("@PLT", "@plt", "@GOTPCREL")


def normalize_symbol(name: str) -> str:
    """Strip IDA/linker decoration (``.caml_x``, ``j_caml_x``, ``caml_x@PLT``, ``__imp_caml_x``)."""
    changed = True
    while changed:
        changed = False
        for p in _PREFIXES:
            if name.startswith(p) and len(name) > len(p):
                name, changed = name[len(p):], True
        for s in _SUFFIXES:
            if name.endswith(s):
                name, changed = name[: -len(s)], True
    return name


class SigTable:
    """Indexed table: resolve a symbol name to its declaration."""

    def __init__(self, entries: Iterable[SigEntry], profile: Profile = DEFAULT_PROFILE,
                 overrides: Iterable[SigOverride] = ()) -> None:
        self.profile = profile
        self._overrides: dict[str, SigOverride] = {
            o.name: o for o in overrides if profile.version < o.below
        }
        self._exact: dict[str, SigEntry] = {}
        self._families: list[SigEntry] = []
        for e in entries:
            if e.name is not None:
                self._exact[e.name] = e
            else:
                self._families.append(e)

    @classmethod
    def load(cls, path: Path | str | None = None, profile: Profile = DEFAULT_PROFILE) -> SigTable:
        return cls(load_table(path), profile, load_overrides(path))

    @property
    def exact_names(self) -> frozenset[str]:
        return frozenset(self._exact)

    def resolve(self, symbol: str) -> ResolvedSig | None:
        """Declaration for ``symbol`` (decoration allowed) or ``None`` if not a known helper."""
        name = normalize_symbol(symbol)
        if not name.startswith("caml_"):
            return None
        o = self._overrides.get(name)
        if o is not None:  # a declaration that differs on this OCaml version
            return ResolvedSig(name, o.decl, o.noreturn, o.ref)
        e = self._exact.get(name)
        if e is not None and e.decl is not None:
            return ResolvedSig(name, e.decl, e.noreturn, e.ref)
        for fam in self._families:
            assert fam.pattern is not None and fam.generator is not None
            m = fam.pattern.match(name)
            if m is None:
                continue
            groups = {k: int(v) for k, v in m.groupdict().items()}
            try:
                decl = GENERATORS[fam.generator](name, groups, self.profile)
            except SigTableError:
                return None  # e.g. caml_curry2_5: matches the shape but not a generated helper
            return ResolvedSig(name, decl, False, fam.ref)
        return None
