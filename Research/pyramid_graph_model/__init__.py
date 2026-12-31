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

try:
    from Research.pyramid_graph_model.m3a_two_pass_ontology_pyramid import M3ATwoPassOntologyPyramid
except ImportError:  # pragma: no cover - optional during staged package loading
    M3ATwoPassOntologyPyramid = None  # type: ignore[assignment,misc]

try:
    from Research.pyramid_graph_model.m3b_todo_depth_pyramid import (
        FocalLineDebugResult,
        M3BTodoDepthPyramid,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    FocalLineDebugResult = None  # type: ignore[assignment,misc]
    M3BTodoDepthPyramid = None  # type: ignore[assignment,misc]

try:
    from Research.pyramid_graph_model.per_node_lab_verifier import PerNodeLabVerifier
except ImportError:  # pragma: no cover - optional during staged package loading
    PerNodeLabVerifier = None  # type: ignore[assignment,misc]

try:
    from Research.pyramid_graph_model.five_module_pyramid_mind import (
        FiveModulePyramidMind,
        M5FinalDeliveryModule,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    FiveModulePyramidMind = None  # type: ignore[assignment,misc]
    M5FinalDeliveryModule = None  # type: ignore[assignment,misc]

try:
    from Research.pyramid_graph_model.rcg_input_certainty import (
        MultiAxisInputCertainty,
        compute_coverage_completeness_axis,
        compute_polarity_axis,
        compute_scope_applicability_axis,
        compute_temporal_freshness_axis,
        evaluate_multi_axis_input_certainty,
        format_certainty_annotated_statement,
        infer_and_annotate_context_item,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    MultiAxisInputCertainty = None  # type: ignore[assignment,misc]
    compute_coverage_completeness_axis = None  # type: ignore[assignment]
    compute_polarity_axis = None  # type: ignore[assignment]
    compute_scope_applicability_axis = None  # type: ignore[assignment]
    compute_temporal_freshness_axis = None  # type: ignore[assignment]
    evaluate_multi_axis_input_certainty = None  # type: ignore[assignment]
    format_certainty_annotated_statement = None  # type: ignore[assignment]
    infer_and_annotate_context_item = None  # type: ignore[assignment]

try:
    from Research.pyramid_graph_model.rcg_git_mindseye_telemetry import (
        MindsEyeMetaLedger,
        RCGGitTimeAxis,
        commit_stage_transition,
        ensure_git_repo,
        list_git_timeline,
        register_self_mind_nodes_in_rcg,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    MindsEyeMetaLedger = None  # type: ignore[assignment,misc]
    RCGGitTimeAxis = None  # type: ignore[assignment,misc]
    commit_stage_transition = None  # type: ignore[assignment]
    ensure_git_repo = None  # type: ignore[assignment]
    list_git_timeline = None  # type: ignore[assignment]
    register_self_mind_nodes_in_rcg = None  # type: ignore[assignment]

try:
    from Research.pyramid_graph_model.atomic_line_normalizer import (
        count_nested_calls_in_expressions,
        normalize_to_atomic_lines,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    count_nested_calls_in_expressions = None  # type: ignore[assignment]
    normalize_to_atomic_lines = None  # type: ignore[assignment]

try:
    from Research.pyramid_graph_model.rcg_line_relational_graph import (
        RCGLineRelationalGraph,
        build_rcg_line_relational_graph,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    RCGLineRelationalGraph = None  # type: ignore[assignment,misc]
    build_rcg_line_relational_graph = None  # type: ignore[assignment]

try:
    from Research.pyramid_graph_model.rcg_connectors import (
        ConnectorBinding,
        ConnectorOperatorHook,
        RCGConnector,
        RCGConnectorRegistry,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    ConnectorBinding = None  # type: ignore[assignment,misc]
    ConnectorOperatorHook = None  # type: ignore[assignment,misc]
    RCGConnector = None  # type: ignore[assignment,misc]
    RCGConnectorRegistry = None  # type: ignore[assignment,misc]

try:
    from Research.pyramid_graph_model.leaf_solver_witness_bridge import (
        BranchHoleSpec,
        LeafWitness,
        MechanicalLeafSolveResult,
        build_hole_spec_from_witnesses,
        format_structured_witness_report,
        lower_exception_sentinels_to_raises,
        parse_structured_witness_report,
        solve_leaf_or_branch_with_mechanical_board,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    BranchHoleSpec = None  # type: ignore[assignment,misc]
    LeafWitness = None  # type: ignore[assignment,misc]
    MechanicalLeafSolveResult = None  # type: ignore[assignment,misc]
    build_hole_spec_from_witnesses = None  # type: ignore[assignment]
    format_structured_witness_report = None  # type: ignore[assignment]
    lower_exception_sentinels_to_raises = None  # type: ignore[assignment]
    parse_structured_witness_report = None  # type: ignore[assignment]
    solve_leaf_or_branch_with_mechanical_board = None  # type: ignore[assignment]

try:
    from Research.pyramid_graph_model import (
        laboratory,
        mind,
        module_arch,
        protocol,
        rcg,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    rcg = None  # type: ignore[assignment]
    protocol = None  # type: ignore[assignment]
    module_arch = None  # type: ignore[assignment]
    laboratory = None  # type: ignore[assignment]
    mind = None  # type: ignore[assignment]

try:
    from Research.pyramid_graph_model.rcg import TwoRCGBridge as PhaseBTwoRCGBridge
except ImportError:  # pragma: no cover - optional during staged package loading
    PhaseBTwoRCGBridge = None  # type: ignore[assignment,misc]

try:
    from Research.pyramid_graph_model.mind import (
        FiveModulePyramidMind as PhaseBFiveModulePyramidMind,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    PhaseBFiveModulePyramidMind = None  # type: ignore[assignment,misc]

try:
    from Research.pyramid_graph_model.protocol import (
        RCGReferenceEnvelope,
        assert_reference_only_envelope,
    )
except ImportError:  # pragma: no cover - optional during staged package loading
    RCGReferenceEnvelope = None  # type: ignore[assignment,misc]
    assert_reference_only_envelope = None  # type: ignore[assignment]

__all__ = [
    "PlanPlanNodeSpec",
    "TwoRCGBridge",
    "PhaseBTwoRCGBridge",
    "PhaseBFiveModulePyramidMind",
    "RCGReferenceEnvelope",
    "assert_reference_only_envelope",
    "rcg",
    "protocol",
    "module_arch",
    "laboratory",
    "mind",
    "LosslessMultiBasisPyramid",
    "LosslessPyramidResult",
    "LosslessTrinity",
    "M1InputAnalysisModule",
    "M2OperationsCoordinatingModule",
    "format_templated_leaf_section",
    "slice_half_lapped_sections",
    "unified_down_instruction",
    "unified_up_instruction",
    "M3ATwoPassOntologyPyramid",
    "M3BTodoDepthPyramid",
    "FocalLineDebugResult",
    "PerNodeLabVerifier",
    "M5FinalDeliveryModule",
    "FiveModulePyramidMind",
    "MultiAxisInputCertainty",
    "compute_scope_applicability_axis",
    "compute_coverage_completeness_axis",
    "compute_polarity_axis",
    "compute_temporal_freshness_axis",
    "evaluate_multi_axis_input_certainty",
    "format_certainty_annotated_statement",
    "infer_and_annotate_context_item",
    "RCGGitTimeAxis",
    "MindsEyeMetaLedger",
    "ensure_git_repo",
    "commit_stage_transition",
    "list_git_timeline",
    "register_self_mind_nodes_in_rcg",
    "normalize_to_atomic_lines",
    "count_nested_calls_in_expressions",
    "build_rcg_line_relational_graph",
    "RCGLineRelationalGraph",
    "RCGConnector",
    "ConnectorBinding",
    "ConnectorOperatorHook",
    "RCGConnectorRegistry",
    "LeafWitness",
    "BranchHoleSpec",
    "MechanicalLeafSolveResult",
    "build_hole_spec_from_witnesses",
    "format_structured_witness_report",
    "parse_structured_witness_report",
    "lower_exception_sentinels_to_raises",
    "solve_leaf_or_branch_with_mechanical_board",
]
