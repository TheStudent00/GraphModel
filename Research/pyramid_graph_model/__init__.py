"""Pyramid-Unified GraphModel package (Phase 1+): Two-RCG Bridge and Lossless Trinity Pyramids."""

from __future__ import annotations

try:
    from Research.pyramid_graph_model.two_rcg_bridge import (
        PlanPlanNodeSpec,
        TwoRCGBridge,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    PlanPlanNodeSpec = None  # type: ignore[assignment,misc]
    TwoRCGBridge = None  # type: ignore[assignment,misc]

try:
    from Research.pyramid_graph_model.lossless_trinity_pyramid import (
        LosslessMultiBasisPyramid,
        LosslessPyramidResult,
        LosslessTrinity,
        M1InputAnalysisModule,
        M2OperationsCoordinatingModule,
        format_templated_leaf_section,
        slice_half_lapped_sections,
        unified_down_instruction,
        unified_up_instruction,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    LosslessMultiBasisPyramid = None  # type: ignore[assignment,misc]
    LosslessPyramidResult = None  # type: ignore[assignment,misc]
    LosslessTrinity = None  # type: ignore[assignment,misc]
    M1InputAnalysisModule = None  # type: ignore[assignment,misc]
    M2OperationsCoordinatingModule = None  # type: ignore[assignment,misc]
    format_templated_leaf_section = None  # type: ignore[assignment]
    slice_half_lapped_sections = None  # type: ignore[assignment]
    unified_down_instruction = None  # type: ignore[assignment]
    unified_up_instruction = None  # type: ignore[assignment]

__all__ = [
    "PlanPlanNodeSpec",
    "TwoRCGBridge",
    "LosslessMultiBasisPyramid",
    "LosslessPyramidResult",
    "LosslessTrinity",
    "M1InputAnalysisModule",
    "M2OperationsCoordinatingModule",
    "format_templated_leaf_section",
    "slice_half_lapped_sections",
    "unified_down_instruction",
    "unified_up_instruction",
]
