"""Proto-GraphModel v0.1 package (PlanPlan FiveModuleMind + Active RCG + Dual-Mode Lab).

Exposes Track 1C core orchestration classes (`PlanPlanDAG`, `FiveModulePipeline`,
`multi_fn_benchmark`) and gracefully re-exports Track 1A (`ActiveRCGCircuit`,
`SessionSafeNodeVault`, `StratifiedMaxSAT`) and Track 1B (`DualModeLab`,
`CallGraphHarvester`, `TeacherEscalationHook`) when present.
"""

from .five_module_pipeline import (
    FiveModulePipeline,
    NodeSolveRecord,
    PipelineRunResult,
    assemble_module_code,
    verify_assembled_module_integration,
)
from .planplan_dag import (
    VALID_DESIGNATIONS,
    PlanNodeSpec,
    PlanPlanCycleError,
    PlanPlanDAG,
    PlanPlanValidationError,
    normalize_designation,
)

__all__ = [
    "VALID_DESIGNATIONS",
    "PlanNodeSpec",
    "PlanPlanCycleError",
    "PlanPlanDAG",
    "PlanPlanValidationError",
    "normalize_designation",
    "FiveModulePipeline",
    "NodeSolveRecord",
    "PipelineRunResult",
    "assemble_module_code",
    "verify_assembled_module_integration",
]

# Optional graceful re-exports from co-node Track 1A & Track 1B modules
try:
    from .session_safe_vault import SessionSafeNodeVault  # type: ignore  # noqa: F401
    from .active_rcg_circuit import ActiveRCGCircuit, WarmHeader  # type: ignore  # noqa: F401
    from .stratified_maxsat import (  # type: ignore  # noqa: F401
        BeliefAtom,
        MaxSATRevisionResult,
        solve_with_stratified_assumptions,
    )
    __all__.extend([
        "SessionSafeNodeVault",
        "ActiveRCGCircuit",
        "WarmHeader",
        "BeliefAtom",
        "MaxSATRevisionResult",
        "solve_with_stratified_assumptions",
    ])
except Exception:
    pass

try:
    from .dual_mode_lab import DualModeLab, LabVerificationResult  # type: ignore  # noqa: F401
    from .call_graph_harvester import CallGraphHarvester  # type: ignore  # noqa: F401
    from .teacher_escalation import (  # type: ignore  # noqa: F401
        EscalationRequest,
        EscalationResponse,
        TeacherEscalationHook,
    )
    __all__.extend([
        "DualModeLab",
        "LabVerificationResult",
        "CallGraphHarvester",
        "EscalationRequest",
        "EscalationResponse",
        "TeacherEscalationHook",
    ])
except Exception:
    pass
