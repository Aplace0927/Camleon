"""OCaml function prototypes as IDA ``__usercall`` declarations.

Ref: ABI doc section 2; asmcomp/amd64/proc.ml loc_arguments. Pure: no ``ida_*``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from src.core import abi
from src.core.abi import DEFAULT_PROFILE, Profile

_BAD_CHARS = re.compile(r"[^A-Za-z0-9_]")


def c_identifier(name: str) -> str:
    """Make ``name`` a valid C identifier (``camlS02_closures.add_274`` -> ``camlS02_closures_add_274``)."""
    out = _BAD_CHARS.sub("_", name or "")
    if not out:
        return "_"
    if out[0].isdigit():
        out = "_" + out
    return out


def valid_arg_names(names: Sequence[str], n: int) -> bool:
    """``names`` can name ``n`` parameters: exactly ``n`` distinct C identifiers, none of them ``env``."""
    return (
        len(names) == n
        and len(set(names)) == n
        and all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", x) is not None and x != "env" for x in names)
    )


def ocaml_prototype(
    name: str,
    arity: int,
    has_env: bool,
    profile: Profile = DEFAULT_PROFILE,
    arg_names: Sequence[str] | None = None,
) -> tuple[str, list[str]]:
    """Return ``(declaration, notes)`` for an OCaml function taking ``|arity|`` values.

    Parameters are ``value a0@<rax>, value a1@<rbx>, ...`` in ``INT_ARG_REGS`` order; with
    ``has_env`` the closure environment is the (arity+1)-th parameter, named ``env``. Only
    the first ``len(INT_ARG_REGS)`` parameters can be expressed; the rest live at
    ``Caml_state + extra_params + 8*k`` and are reported in ``notes``.
    Tupled functions (negative arity): the full-application entry takes ``|arity|`` args.
    ``arg_names`` (Phase 2 / S1, the Stdlib knowledge base): one name per argument instead of ``a<i>``; used only
    when there are exactly ``|arity|`` distinct valid identifiers, else ignored.
    """
    n = abs(arity)
    params: list[str] = []
    notes: list[str] = []
    named = list(arg_names) if arg_names is not None and valid_arg_names(arg_names, n) else None
    labels = (named or [f"a{i}" for i in range(n)]) + (["env"] if has_env else [])
    for i, label in enumerate(labels):
        loc = profile.arg_location(i)
        if isinstance(loc, str):
            params.append(f"value {label}@<{loc}>")
        else:
            notes.append(f"arg {i + 1} ({label}) at [{abi.DOMAIN_STATE_REG}+0x{loc:X}]")
    ident = c_identifier(name)
    decl = f"value __usercall {ident}@<{abi.RETURN_REG}>({', '.join(params)});"
    return decl, notes
