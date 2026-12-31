"""Modularized Pyramid, Core, and Trinity architecture package (Pillar 2)."""

from __future__ import annotations

from .core import (
    CoreFrontDoorBundle,
    LosslessCore,
    annotate_slot_certainty_directive,
    certainty_to_attention_gain,
)
from .pyramid import (
    CANONICAL_MODULE_IDENTITIES,
    LosslessMultiBasisPyramid,
    LosslessPyramidResult,
    assert_lexical_purity,
    compute_key_sig64,
    cosine_sim,
    format_templated_leaf_section,
    resolve_module_identity,
    slice_half_lapped_sections,
    unified_down_instruction,
    unified_up_instruction,
)
from .trinity import (
    ContextCore,
    LosslessTrinity,
    ServiceCore,
    StateCore,
)

__all__ = [
    "CANONICAL_MODULE_IDENTITIES",
    "ContextCore",
    "CoreFrontDoorBundle",
    "LosslessCore",
    "LosslessMultiBasisPyramid",
    "LosslessPyramidResult",
    "LosslessTrinity",
    "ServiceCore",
    "StateCore",
    "annotate_slot_certainty_directive",
    "assert_lexical_purity",
    "certainty_to_attention_gain",
    "compute_key_sig64",
    "cosine_sim",
    "format_templated_leaf_section",
    "resolve_module_identity",
    "slice_half_lapped_sections",
    "unified_down_instruction",
    "unified_up_instruction",
]
