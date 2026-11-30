"""Base IDA local types beyond ``value`` / header / closinfo (WP1.1).

Registered through ``config/types.toml`` (contract C5): each class has an idempotent
``plugin_initialize() -> bool``. ``caml_domain_state`` depends on the OCaml version, so besides
the default-profile registration at plugin init there is :func:`declare_domain_state`, which the
identify actions call once the profile has been detected. An existing definition is replaced only
when its Camleon marker and exact layout agree on the previous profile.

Ref: runtime/caml/domain_state.tbl (offsets per version: ABI doc section 7),
runtime/caml/mlvalues.h (Double_val / custom blocks).
"""

from __future__ import annotations

from src.core import abi
from src.ida import log, types

DOMAIN_STATE_TYPE = "caml_domain_state"
DOMAIN_MARKER = "Camleon: caml_domain_state layout for"  # type comment: ours, not from DWARF
DOUBLE_TYPE = "OCamlDouble"
CUSTOM_TYPE = "OCamlCustom"


def domain_state_compatible(profile: abi.Profile) -> bool:
    """Whether the existing type safely exposes the OCaml fields used by Camleon."""
    abi.require_supported(profile)
    fields = [
        (
            name, offset,
            abi.NUM_EXTRA_PARAMS * abi.WORD_SIZE if name == "extra_params" else abi.WORD_SIZE,
        )
        for name, offset in profile.domain_state.named_fields()
    ]
    return types.struct_has_fields(DOMAIN_STATE_TYPE, fields)


def _runtime_import(profile: abi.Profile) -> bool:
    """The runtime's own definition imported from DWARF: most member names, but no ``young_limit``.

    DWARF describes ``young_limit`` as an atomic, which IDA imports as an anonymous gap; that missing
    member is what makes the type useless for r14. A type that has ``young_limit`` (imported from a
    header, or edited) is somebody's deliberate definition and is never replaced here."""
    want = {n for n, _ in profile.domain_state.named_fields()} - {"young_limit", "extra_params"}
    have = types.struct_member_names(DOMAIN_STATE_TYPE)
    return "young_limit" not in have and bool(want) and len(want & have) * 4 >= len(want) * 3


def domain_state_fields(profile: abi.Profile) -> list[str]:
    """Field declarations for ``caml_domain_state`` of ``profile`` (named members + padding)."""
    abi.require_supported(profile)
    return [decl for _off, _name, decl in abi.domain_state_members(profile.domain_state)]


def declare_domain_state(profile: abi.Profile) -> bool:
    """Ensure the type fits ``profile``, preserving imported and edited definitions.

    False means consumers must not use this type to interpret profile-specific offsets.
    Raises :class:`abi.UnsupportedOCamlVersion` for OCaml 4.x profiles.
    """
    wanted = domain_state_fields(profile)
    current = types.get_named_tinfo(DOMAIN_STATE_TYPE)
    marker = types.get_type_cmt(DOMAIN_STATE_TYPE) if current is not None else ""
    compatible = current is not None and domain_state_compatible(profile)
    prefix = f"{DOMAIN_MARKER} OCaml "
    previous_name = (
        marker.removeprefix(prefix).removesuffix("+flambda")
        if marker.startswith(prefix) else ""
    )
    previous = abi.PROFILES.get(previous_name)
    if compatible:
        # A compatible imported type remains imported; never claim it as ours.
        return True
    if current is not None and not marker.startswith(prefix) and _runtime_import(profile):
        # The runtime's own definition imported from DWARF: ``young_limit`` is an anonymous gap
        # there (its atomic type is not representable), so it cannot type r14. Replaced, as before
        # N17, unless the user annotated its members.
        if types.struct_has_member_comments(DOMAIN_STATE_TYPE):
            log.warn(f"preserving incompatible {DOMAIN_STATE_TYPE} (members carry user comments)")
            return False
        log.info(f"replacing {DOMAIN_STATE_TYPE} imported from debug info (it lacks the fields of OCaml {profile.name})")
    elif current is not None and (
        previous is None
        or not types.layout_matches(DOMAIN_STATE_TYPE, domain_state_fields(previous))
        or types.struct_has_member_comments(DOMAIN_STATE_TYPE)
    ):
        log.warn(f"preserving incompatible {DOMAIN_STATE_TYPE} (foreign or edited layout)")
        return False
    if not types.declare(f"struct {DOMAIN_STATE_TYPE} {{ {'; '.join(wanted)}; }};"):
        return False
    types.mark_struct(DOMAIN_STATE_TYPE, f"{DOMAIN_MARKER} OCaml {profile.name}")
    tif = types.get_named_tinfo(DOMAIN_STATE_TYPE)
    if tif is None or not domain_state_compatible(profile):
        log.error(f"{DOMAIN_STATE_TYPE} declaration does not match OCaml {profile.name}")
        return False
    log.debug(f"{DOMAIN_STATE_TYPE} declared for OCaml {profile.name}")
    return True


class CamlDomainState:
    """``caml_domain_state`` for the default profile (re-declared at identify time)."""

    @classmethod
    def plugin_initialize(cls) -> bool:
        # Keep an existing definition: it may already be the detected profile's layout.
        if types.type_exists(DOMAIN_STATE_TYPE):
            return True
        return declare_domain_state(abi.DEFAULT_PROFILE)


class OCamlDouble:
    """Boxed float payload: one IEEE double after the header (Double_tag, wosize 1)."""

    @classmethod
    def plugin_initialize(cls) -> bool:
        return types.ensure_struct(DOUBLE_TYPE, ["double d"])


class OCamlCustom:
    """Custom block prefix: field 0 is the ``custom_operations*``; payload follows.

    Boxed Int32/Int64/Nativeint are ``[ops; payload]`` (wosize 2). Bigger payloads extend the
    object past this struct.
    """

    @classmethod
    def plugin_initialize(cls) -> bool:
        return types.ensure_struct(CUSTOM_TYPE, ["void *ops"])
