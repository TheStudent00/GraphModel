---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.classify_structural_vs_behavioral_tier
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: classify_structural_vs_behavioral_tier
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_2_blame_and_verdict/node_0_5_3_2_2_classify_structural_vs_behavioral_tier/CORE_0_5_3_2_2_classify_structural_vs_behavioral_tier.md
super_node:
    name: blame_and_verdict
    path: ../CORE_0_5_3_2_blame_and_verdict.md
sub_nodes: []
---

# CORE 0_5_3_2_2 — classify_structural_vs_behavioral_tier

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.classify_structural_vs_behavioral_tier
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [blame_and_verdict](../CORE_0_5_3_2_blame_and_verdict.md)

## sub_nodes

*(none yet)*

## definition

Anti-rubber-stamp zero-LLM tier classifier (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) that separates empirical behavioral proof from syntax/AST/arity structural passes (`STRUCTURAL_OOP_PASS`) and exception-class fast checks. Computes exact `(certainty_tier, structural_only, certainty_u, direct_weight, behavioral_verification_pending_at_super_node, needs_blame_and_revision)` metadata (`m4_llm_calls == 0`) so unexecuted behavioral helpers can never receive `>= 0.85` behavioral certainty.

## rcg_reads_and_writes

- **Reads:** Consumes execution counts (`behavioral_cases_executed`), solver proof flags (`solver_proven`, `verified_shield_active`), exception classification (`is_exception_class` from `[0_5_3_2_1]`), and stepping-sine continuum score `u_cont` computed via `compute_stepping_sine_continuum` (`[0_5_0_3]`).
- **Writes:** Performs no direct graph writes; returns the structured classification dictionary stamped onto `@rcg/lab/observation/...`, `WarmHeader`, and `ProposeGlobalUpdate` records by `VerdictAndBlameRouter.stamp_rung0_observation` (`[0_5_3_2_4_0]`).

## algorithm_and_logic

1. Signature: `classify_structural_vs_behavioral_tier(*, passed: bool, behavioral_cases_executed: int, u_cont: float, solver_proven: bool = False, is_exception_class: bool = False, verified_shield_active: bool = False, stage_reached: str = "") -> Dict[str, Any]`.
2. Clamp `u_clamped = max(0.0, min(1.0, float(u_cont)))` and evaluate the four mutually exclusive branches in strict order:
   - **Branch 1 (`behavioral_failed`):** When `not passed`, return `certainty_tier="behavioral_failed"`, `structural_only=False`, `certainty_u=min(0.45, u_clamped)`, `direct_weight=1.00`, `behavioral_verification_pending_at_super_node=False`, `needs_blame_and_revision=True`, `exclude_from_repair_queue=False`. Empirical refutation is sacred `Rung 0` truth (`DIRECT=1.00`) and triggers fault localization, blame routing, and `StratifiedMaxSAT` belief revision (`[0_5_0_4]`).
   - **Branch 2 (`exception_structural_pass`):** When `passed` and `is_exception_class` (passing `_verify_exception_fast` inheritance and instantiation gates), return `certainty_tier="exception_structural_pass"`, `structural_only=True`, `certainty_u=0.80`, `direct_weight=0.50`, `behavioral_verification_pending_at_super_node=False`, `needs_blame_and_revision=False`, `exclude_from_repair_queue=True`.
   - **Branch 3 (`behavioral_proven`):** When `passed` and (`behavioral_cases_executed > 0` or `solver_proven`), compute `cert = 1.0 if (solver_proven or verified_shield_active) else max(0.92, u_clamped)`, and return `certainty_tier="behavioral_proven"`, `structural_only=False`, `certainty_u=cert`, `direct_weight=1.00`, `behavioral_verification_pending_at_super_node=False`, `needs_blame_and_revision=False`, `exclude_from_repair_queue=False`.
   - **Branch 4 (`structural_only`):** Remaining `passed=True` cases where `behavioral_cases_executed == 0` and `not solver_proven` and `not is_exception_class` (e.g., `stage_reached in {"structural_only", "helper_structural_oop_gate"}` / `STRUCTURAL_OOP_PASS`): return `certainty_tier="structural_only"`, `structural_only=True`, `certainty_u=min(0.65, max(0.45, u_clamped))` (strictly `< 0.70`, never `>= 0.85`), `direct_weight=0.50`, `behavioral_verification_pending_at_super_node=True`, `needs_blame_and_revision=False`, `exclude_from_repair_queue=False`.
3. Include `m4_llm_calls=0` and `stage_reached` echo in the returned classification dictionary.

## edge_cases_and_invariants

- **Anti-Rubber-Stamp Ceiling:** Any non-exception node with `passed=True` and `behavioral_cases_executed == 0` and `not solver_proven` MUST satisfy `structural_only is True` and `0.45 <= certainty_u <= 0.65 < 0.70`. Even if `u_cont == 0.99`, it MUST be clamped down to `<= 0.65`.
- **Failure Precedence Over Exception Flag:** If an exception class fails `_verify_exception_fast` (`passed=False`), Branch 1 runs first so the broken exception definition is flagged `behavioral_failed` (`certainty_u <= 0.45`, `direct_weight=1.00`) for repair.
- **Negative Case-Count Guard:** Treat `behavioral_cases_executed < 0` identically to `0` so malformed runner telemetry can never accidentally trigger `behavioral_proven`.
- **Zero-LLM Guarantee:** Pure deterministic numeric and boolean classification (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Consumes `behavioral_cases_executed` and `stage_reached` from `code_runner` (`[0_5_3_0]`), `solver_proven` from `mechanical_solvers` (`[0_5_3_1]`), `is_exception_class` from `exclude_exception_class_symbols` (`[0_5_3_2_1]`), and `u_cont` from `certainty` (`[0_5_0_3]`).
- **Co-Nodes:** Invoked directly by `VerdictAndBlameRouter.stamp_rung0_observation` (`[0_5_3_2_4_0]`) to populate `LabVerdict` (`[0_5_3_2_0]`).
- **Downstream Dependents:** Drives `certainty_to_attention_gain` (`[0_5_0_3]`), `belief_revision` (`[0_5_0_4]`), and `super_node` integration behavioral follow-up checks in `M4LaboratoryVerificationModule` (`[0_5_4_3]`).

## design

```yaml
inputs:
  - name: passed
    type: bool
    kw_only: true
    kind: kw_only
    description: Overall deterministic check outcome from code_runner or mechanical_solvers.
  - name: behavioral_cases_executed
    type: int
    kw_only: true
    kind: kw_only
    description: Count of executed M3C IO_CASES or M1 worked examples (0 for syntax/AST-only gates).
  - name: u_cont
    type: float
    kw_only: true
    kind: kw_only
    description: Stepping-sine continuum certainty score from [0_5_0_3] in [0.0, 1.0].
  - name: solver_proven
    type: bool
    default: false
    kw_only: true
    kind: kw_only
    description: True when mechanical_solvers produced a verified 0-LLM solution.
  - name: is_exception_class
    type: bool
    default: false
    kw_only: true
    kind: kw_only
    description: True when exclude_exception_class_symbols classified the symbol as an exception class.
  - name: verified_shield_active
    type: bool
    default: false
    kw_only: true
    kind: kw_only
    description: True when a prior verified shield locks high behavioral certainty.
  - name: stage_reached
    type: str
    default: ""
    kw_only: true
    kind: kw_only
    description: Stage label emitted by code_runner (for example STRUCTURAL_OOP_PASS or behavioral_suite).
outputs:
  name: tier_classification
  type: Dict[str, Any]
  description: Dict containing certainty_tier, structural_only, certainty_u, direct_weight, behavioral_verification_pending_at_super_node, needs_blame_and_revision, and exclude_from_repair_queue.
raises: []
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
    name: certainty
    contract: compute_stepping_sine_continuum
    description: Supplies smooth continuum input u_cont and consumes calibrated certainty_u for 4D attention_gain_v1.
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.exclude_exception_class_symbols
    name: exclude_exception_class_symbols
    contract: is_exception_class_symbol
    description: Supplies is_exception_class to separate exception_structural_pass from structural_only helpers.
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.stamp_rung0_observation
    name: stamp_rung0_observation
    contract: stamp_rung0_observation
    description: Commits the returned tier metadata into RCG observation nodes and LabVerdict.
```

Phase B target: `Research/pyramid_graph_model/laboratory/blame_and_verdict.py` (compat: `Research/pyramid_graph_model/per_node_lab_verifier.py`, `Research/pyramid_graph_model/general_lab_verifier.py`).
