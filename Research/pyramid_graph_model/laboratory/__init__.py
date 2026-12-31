"""Zero-LLM empirical laboratory verification package (Pillar 3 — `[0_5_3]`).

Exposes the three zero-LLM (`m4_llm_calls == 0`) sub-modules:
- `code_runner` (`[0_5_3_0]`): isolated `python -I -B` execution, structural/OOP/delegation gates,
  traceback capture, and `WITNESS_TABLE_JSON:` extraction.
- `mechanical_solvers` (`[0_5_3_1]`): `LeafWitness`, `BranchHoleSpec`, `MechanicalLeafSolveResult`,
  `extract_worked_examples_for_board`, `AutoDataSynthesizer`, and `MechanicalSolverBoard` over
  `EUSolver`, `SyPet`, `Hoogle+`, and `Mechanical Frame Solver`.
- `blame_and_verdict` (`[0_5_3_2]`): `LabVerdict`, `exclude_exception_class_symbols`,
  `classify_structural_vs_behavioral_tier`, `localize_failing_symbols`, and `VerdictAndBlameRouter`
  with sacred `Rung 0` stamping and strict reference-only `RCGReferenceEnvelope` returns.
"""

from __future__ import annotations

from .blame_and_verdict import (
    CERTAINTY_TIERS,
    LabVerdict,
    ProposeGlobalUpdate,
    VerdictAndBlameRouter,
    classify_structural_vs_behavioral_tier,
    compute_stepping_sine_continuum,
    exclude_exception_class_symbols,
    is_exception_class_symbol,
    localize_failing_symbols,
    select_repair_target_respecting_shield,
)
from .code_runner import (
    BehavioralVerificationResult,
    IsolatedCodeRunner,
    ModuleConflictReport,
    TestCaseFailure,
    build_conflict_reports,
    build_isolated_runner_script,
    capture_execution_traceback,
    check_composer_ast_delegation,
    is_component_class_node,
    is_exception_node,
    is_internal_helper_node,
    is_non_crashing_value_mismatch,
    run_oop_safety_gate,
    run_structural_contract_gate,
    run_structural_gates,
)
from .mechanical_solvers import (
    DEFAULT_SOLVER_ORDER,
    DEFAULT_TOWER_SUBMIT_BIN,
    EXCEPTION_SENTINEL_PREFIX,
    AutoDataSynthesizer,
    BranchHoleSpec,
    LeafWitness,
    MechanicalLeafSolveResult,
    MechanicalSolverBoard,
    build_hole_spec_from_witnesses,
    decode_exception_sentinel,
    encode_exception_sentinel,
    extract_worked_examples_for_board,
    format_structured_witness_report,
    is_dispatch_eligible,
    lower_exception_sentinels_to_raises,
    parse_structured_witness_report,
    probe_callable_against_witnesses,
    run_shared_board_in_process,
    solve_leaf_or_branch_with_mechanical_board,
    verify_code_on_witness_pool,
)

__all__ = [
    # code_runner [0_5_3_0]
    "TestCaseFailure",
    "BehavioralVerificationResult",
    "ModuleConflictReport",
    "run_structural_gates",
    "run_oop_safety_gate",
    "run_structural_contract_gate",
    "check_composer_ast_delegation",
    "build_isolated_runner_script",
    "capture_execution_traceback",
    "IsolatedCodeRunner",
    "is_exception_node",
    "is_component_class_node",
    "is_internal_helper_node",
    "is_non_crashing_value_mismatch",
    "build_conflict_reports",
    # mechanical_solvers [0_5_3_1]
    "EXCEPTION_SENTINEL_PREFIX",
    "DEFAULT_SOLVER_ORDER",
    "DEFAULT_TOWER_SUBMIT_BIN",
    "LeafWitness",
    "BranchHoleSpec",
    "build_hole_spec_from_witnesses",
    "MechanicalLeafSolveResult",
    "encode_exception_sentinel",
    "decode_exception_sentinel",
    "format_structured_witness_report",
    "parse_structured_witness_report",
    "lower_exception_sentinels_to_raises",
    "probe_callable_against_witnesses",
    "verify_code_on_witness_pool",
    "extract_worked_examples_for_board",
    "is_dispatch_eligible",
    "AutoDataSynthesizer",
    "MechanicalSolverBoard",
    "run_shared_board_in_process",
    "solve_leaf_or_branch_with_mechanical_board",
    # blame_and_verdict [0_5_3_2]
    "CERTAINTY_TIERS",
    "LabVerdict",
    "ProposeGlobalUpdate",
    "is_exception_class_symbol",
    "exclude_exception_class_symbols",
    "classify_structural_vs_behavioral_tier",
    "localize_failing_symbols",
    "select_repair_target_respecting_shield",
    "VerdictAndBlameRouter",
    "compute_stepping_sine_continuum",
]
