"""Phase B Pillar 4 M3 Code Implementation Package (`M3A`, `M3B`, `M3C`).

Unifies:
  - `m3a_architecture_planning`: Two-pass Reflective Call Graph ontology planner
    and advisory structural failure diagnoser (`M3A`).
  - `m3b_code_building_and_repair`: Symmetry-matched code synthesis, dormant-until-escalated
    semantic compound-line simplifier, and AST-block Repair Report 3D Pyramid (`M3B`).
  - `m3c_test_authoring`: Node-scoped behavioral `IO_CASES` authoring and
    `CONFLICT_FLAGGED_M3B_VS_M3C` conflict preservation (`M3C`).
"""

from __future__ import annotations

from .m3a_architecture_planning import (
    M1FallbackPyramid,
    M3ATwoPassOntologyPyramid,
    NodeFailureDiagnosis,
    OntologyNodeSpec,
    TwoPassExpansionStats,
    TwoPassOntologyResult,
    _m3a_down_instruction,
    _m3a_up_instruction,
    _normalize_subnode_entries,
    build_m1_fallback_pyramid,
    collapse_single_subnode_wrappers,
    compute_bottom_up_waves,
    rehydrate_ontology_result,
    sanitize_planplan_text,
    validate_planplan_lexicon,
)
from .m3b_code_building_and_repair import (
    MAX_ISOLATED_NODE_LINES,
    FocalLineDebugResult,
    M3BSynthesisResult,
    M3BTodoDepthPyramid,
    TodoSlotSpec,
    detect_missing_symbol_short_circuit,
    find_open_todo_slots,
    group_target_body_ast_blocks,
    is_unimplemented_stub_function,
    sanitize_generated_code,
)
from .m3c_test_authoring import (
    M3CTestAuthorPyramid,
    M3CTestSuiteArtifact,
    build_emit_prompt,
    validate_emitted_io_cases,
)

__all__ = [
    "FocalLineDebugResult",
    "M1FallbackPyramid",
    "M3ATwoPassOntologyPyramid",
    "M3BSynthesisResult",
    "M3BTodoDepthPyramid",
    "M3CTestAuthorPyramid",
    "M3CTestSuiteArtifact",
    "MAX_ISOLATED_NODE_LINES",
    "NodeFailureDiagnosis",
    "OntologyNodeSpec",
    "TodoSlotSpec",
    "TwoPassExpansionStats",
    "TwoPassOntologyResult",
    "_m3a_down_instruction",
    "_m3a_up_instruction",
    "_normalize_subnode_entries",
    "build_emit_prompt",
    "build_m1_fallback_pyramid",
    "collapse_single_subnode_wrappers",
    "compute_bottom_up_waves",
    "detect_missing_symbol_short_circuit",
    "find_open_todo_slots",
    "group_target_body_ast_blocks",
    "is_unimplemented_stub_function",
    "rehydrate_ontology_result",
    "sanitize_generated_code",
    "sanitize_planplan_text",
    "validate_emitted_io_cases",
    "validate_planplan_lexicon",
]
