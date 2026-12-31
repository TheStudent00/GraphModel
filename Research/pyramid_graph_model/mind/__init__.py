"""Five-Module Pyramid Mind package (Pillar 4).

Re-exports all public Pillar 4 classes and functions across:
- `m1_input_analysis` (`[0_5_4_0]`)
- `m2` (`[0_5_4_1]`: coordinator + 3 `local_depth=0` liaisons)
- `m3` (`[0_5_4_2]`: M3A architecture planning, M3B code building/repair, M3C test authoring)
- `m4_laboratory_verification` (`[0_5_4_3]`: strictly zero-LLM verification)
- `m5_final_delivery` (`[0_5_4_4]`: strictly zero-LLM delivery, RCG 1 compiler, MindsEye telemetry)
- `orchestrator` (`[0_5_4_5]`: star/hub `FiveModulePyramidMind` & post-hoc grading)
"""

from __future__ import annotations

try:
    from . import m1_input_analysis as _m1_mod

    M1InputAnalysisModule = getattr(_m1_mod, "M1InputAnalysisModule", None)
    normalize_example_cases = getattr(_m1_mod, "normalize_example_cases", None)
except ImportError:  # pragma: no cover - optional during staged package loading
    M1InputAnalysisModule = None  # type: ignore[assignment,misc]
    normalize_example_cases = None  # type: ignore[assignment]

try:
    from . import m2 as _m2_mod

    M2OperationsCoordinatingModule = getattr(_m2_mod, "M2OperationsCoordinatingModule", None)
    ImplementationLiaison = getattr(_m2_mod, "ImplementationLiaison", None)
    LaboratoryLiaison = getattr(_m2_mod, "LaboratoryLiaison", None)
    DeliveryLiaison = getattr(_m2_mod, "DeliveryLiaison", None)
except ImportError:  # pragma: no cover - optional during staged package loading
    M2OperationsCoordinatingModule = None  # type: ignore[assignment,misc]
    ImplementationLiaison = None  # type: ignore[assignment,misc]
    LaboratoryLiaison = None  # type: ignore[assignment,misc]
    DeliveryLiaison = None  # type: ignore[assignment,misc]

try:
    from . import m3 as _m3_mod

    M3ATwoPassOntologyPyramid = getattr(_m3_mod, "M3ATwoPassOntologyPyramid", None)
    M3BTodoDepthPyramid = getattr(_m3_mod, "M3BTodoDepthPyramid", None)
    M3CTestAuthorPyramid = getattr(_m3_mod, "M3CTestAuthorPyramid", None)
    sanitize_generated_code = getattr(_m3_mod, "sanitize_generated_code", None)
    group_target_body_ast_blocks = getattr(_m3_mod, "group_target_body_ast_blocks", None)
    detect_missing_symbol_short_circuit = getattr(
        _m3_mod, "detect_missing_symbol_short_circuit", None
    )
    build_emit_prompt = getattr(_m3_mod, "build_emit_prompt", None)
    validate_emitted_io_cases = getattr(_m3_mod, "validate_emitted_io_cases", None)
except ImportError:  # pragma: no cover - optional during staged package loading
    M3ATwoPassOntologyPyramid = None  # type: ignore[assignment,misc]
    M3BTodoDepthPyramid = None  # type: ignore[assignment,misc]
    M3CTestAuthorPyramid = None  # type: ignore[assignment,misc]
    sanitize_generated_code = None  # type: ignore[assignment]
    group_target_body_ast_blocks = None  # type: ignore[assignment]
    detect_missing_symbol_short_circuit = None  # type: ignore[assignment]
    build_emit_prompt = None  # type: ignore[assignment]
    validate_emitted_io_cases = None  # type: ignore[assignment]

from .m4_laboratory_verification import (
    LabVerdict,
    M4LaboratoryVerificationModule,
    NodeVerificationOutcome,
    ProposeGlobalUpdate,
    classify_structural_vs_behavioral_tier,
    select_repair_target_respecting_shield,
)
from .m5_final_delivery import (
    BoundaryAuditReport,
    BoundaryAuditSummary,
    M5DeliveryPackage,
    M5DeliveryReport,
    M5DeliveryReportGenerator,
    M5FinalDeliveryModule,
    NodeDeliveryEntry,
    STATUS_ESCALATED_SOLVED_VS_OPEN,
    STATUS_VERIFIED_DELIVERED,
    TERMINAL_CONTACT_DIRECTIVE,
    TRIGGER_M2_OUTPUT_LIAISON_ESCALATION,
    TRIGGER_M4_VERIFIED_PASS,
    audit_delivery_boundaries,
    audit_logistics_boundaries,
    build_m5_delivery_report,
    compile_rcg1_planplan_tree,
    export_m5_delivery_report,
    extract_node_test_counts,
    render_plain_english_report,
)
from .orchestrator import (
    FiveModuleMindResult,
    FiveModulePyramidMind,
    grade_post_hoc_held_out,
)

__all__ = [
    "BoundaryAuditReport",
    "BoundaryAuditSummary",
    "DeliveryLiaison",
    "FiveModuleMindResult",
    "FiveModulePyramidMind",
    "ImplementationLiaison",
    "LabVerdict",
    "LaboratoryLiaison",
    "M1InputAnalysisModule",
    "M2OperationsCoordinatingModule",
    "M3ATwoPassOntologyPyramid",
    "M3BTodoDepthPyramid",
    "M3CTestAuthorPyramid",
    "M4LaboratoryVerificationModule",
    "M5DeliveryPackage",
    "M5DeliveryReport",
    "M5DeliveryReportGenerator",
    "M5FinalDeliveryModule",
    "NodeDeliveryEntry",
    "NodeVerificationOutcome",
    "ProposeGlobalUpdate",
    "STATUS_ESCALATED_SOLVED_VS_OPEN",
    "STATUS_VERIFIED_DELIVERED",
    "TERMINAL_CONTACT_DIRECTIVE",
    "TRIGGER_M2_OUTPUT_LIAISON_ESCALATION",
    "TRIGGER_M4_VERIFIED_PASS",
    "audit_delivery_boundaries",
    "audit_logistics_boundaries",
    "build_emit_prompt",
    "build_m5_delivery_report",
    "classify_structural_vs_behavioral_tier",
    "compile_rcg1_planplan_tree",
    "detect_missing_symbol_short_circuit",
    "export_m5_delivery_report",
    "extract_node_test_counts",
    "grade_post_hoc_held_out",
    "group_target_body_ast_blocks",
    "normalize_example_cases",
    "render_plain_english_report",
    "sanitize_generated_code",
    "select_repair_target_respecting_shield",
    "validate_emitted_io_cases",
]
