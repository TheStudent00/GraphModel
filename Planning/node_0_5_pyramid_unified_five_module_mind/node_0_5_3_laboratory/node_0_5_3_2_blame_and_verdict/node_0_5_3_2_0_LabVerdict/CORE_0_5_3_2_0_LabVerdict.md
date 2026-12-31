---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.LabVerdict
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: LabVerdict
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_2_blame_and_verdict/node_0_5_3_2_0_LabVerdict/CORE_0_5_3_2_0_LabVerdict.md
super_node:
    name: blame_and_verdict
    path: ../CORE_0_5_3_2_blame_and_verdict.md
sub_nodes: []
---

# CORE 0_5_3_2_0 — LabVerdict

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.LabVerdict
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [blame_and_verdict](../CORE_0_5_3_2_blame_and_verdict.md)

## sub_nodes

*(none yet)*

## definition

Pure zero-LLM empirical verdict `@dataclass` (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) capturing `M4` Laboratory verification outcomes without mutating `M3A`, `M3B`, or global `Reflective Call Graph` (`RCG`) state directly. Enforces strict `m4_llm_calls == 0` accounting, records anti-rubber-stamp tier and `Rung 0` certainty metadata (`structural_only`, `certainty_tier`, `certainty_u`, `direct_weight`), and enforces Write-Before-Send via `verdict_rcg_ref` and a validated `outbound_envelope` (`RCGReferenceEnvelope`).

## rcg_reads_and_writes

- **Reads:** Dereferences no raw graph state by itself; populated strictly from outputs of `classify_structural_vs_behavioral_tier` (`[0_5_3_2_2]`), `VerdictAndBlameRouter.stamp_rung0_observation` (`[0_5_3_2_4_0]`), and `VerdictAndBlameRouter.route_implicated_subnode_blame` (`[0_5_3_2_4_1]`).
- **Writes:** Produces no direct graph mutations; binds `verdict_rcg_ref` (`@rcg/lab/observation/<node_id>/r<round_idx>`) and `implicated_subnode_refs` (`@rcg/lab/blame/<super_id>/<sub_id>`) only after those nodes and edges have been persisted into `ActiveRCGCircuit` (`[0_5_0_2]`).

## algorithm_and_logic

1. Instantiate `@dataclass class LabVerdict` with the 21 typed verdict fields: required identity and classification fields (`node_id`, `symbol_name`, `passed`, `structural_only`, `certainty_tier`, `certainty_u`, `direct_weight`, `report`) followed by optional evidence, blame, and reference-envelope fields using `field(default_factory=...)` for mutable collections.
2. In `__post_init__`, validate four non-negotiable invariants deterministically in `O(1)` time:
   - Assert `m4_llm_calls == 0` (raise `ValueError` if any nonzero LLM call count is supplied).
   - Assert `certainty_tier` belongs to `{"behavioral_proven", "structural_only", "behavioral_failed", "exception_structural_pass"}` and enforce the `< 0.70` ceiling when `structural_only is True` and `certainty_tier == "structural_only"`.
   - When `verdict_rcg_ref` is non-empty, require it to start with `@rcg/` and require every entry in `implicated_subnode_refs` to start with `@rcg/`.
   - When `outbound_envelope` is provided, verify it passes `assert_reference_only_envelope` (`[0_5_1_1]`) and references `verdict_rcg_ref` when `verdict_rcg_ref` is set (Write-Before-Send).
3. Expose `to_dict(self) -> Dict[str, Any]` returning a JSON-serializable dictionary via `dataclasses.asdict(self)` for audit logging in `RCG 1` and `stage_messages.json`.

## edge_cases_and_invariants

- **Pure `M4` Separation:** `LabVerdict` never executes code, never calls any LLM (`m4_llm_calls == 0`), and never edits `M3A` plans or `M3B` implementations.
- **Mutable Default Isolation:** `callable_profiles`, `negative_constraints`, `belief_revision`, `conflict_reports`, and `implicated_subnode_refs` use `dataclasses.field(default_factory=list|dict)` so instances never share mutable state.
- **Write-Before-Send Enforcement:** An `outbound_envelope` containing raw source code, raw tracebacks, or unregistered non-`@rcg/` references is rejected at construction time.
- **Bounded Numeric Ranges:** `certainty_u` is clamped/validated in `[0.0, 1.0]` and `direct_weight` is strictly `1.00` for empirical `Rung 0` verdicts/refutations or `0.50` for `structural_only` passes.

## co_node_boundaries

- **Upstream Premises:** Populated by `VerdictAndBlameRouter` (`[0_5_3_2_4]`) from `classify_structural_vs_behavioral_tier` (`[0_5_3_2_2]`) and `localize_failing_symbols` (`[0_5_3_2_3]`).
- **Co-Nodes:** Validated against `assert_reference_only_envelope` (`[0_5_1_1]`) and `RCGReferenceEnvelope` (`[0_5_1_0]`).
- **Downstream Dependents:** Returned by `m4_laboratory_verification` (`[0_5_4_3]`) to `laboratory_liaison` (`[0_5_4_1_2]`) and serialized into `RCG 1` audit records.

## design

```yaml
decorator: dataclass
bases: []
inputs:
  - name: node_id
    type: str
    description: Canonical node identifier under verification.
  - name: symbol_name
    type: str
    description: Target Python symbol name associated with node_id.
  - name: passed
    type: bool
    description: True when verification passed at the recorded tier; False on empirical or structural failure.
  - name: structural_only
    type: bool
    description: True when only structural, AST, arity, or exception checks executed without behavioral cases or solver proof.
  - name: certainty_tier
    type: str
    description: One of behavioral_proven, structural_only, behavioral_failed, or exception_structural_pass.
  - name: certainty_u
    type: float
    description: Calibrated certainty score in [0.0, 1.0]; strictly < 0.70 when structural_only is True for behavioral helpers.
  - name: direct_weight
    type: float
    description: Rung 0 empirical weight (1.00 for behavioral/refutation truth, 0.50 for structural_only).
  - name: report
    type: str
    description: Human-readable verification summary and witness excerpt stored inside the committed RCG node.
  - name: counterexample_trace
    type: str
    default: ""
    description: Bounded failure traceback and expected-vs-observed counterexample trace.
  - name: concrete_evidence
    type: str
    default: ""
    description: Formatted concrete assertion failure or mechanical witness evidence string.
  - name: callable_profiles
    type: List[Dict[str, Any]]
    default: field(default_factory=list)
    description: Structured witness and mechanical board profile records extracted for the node.
  - name: negative_constraints
    type: List[Dict[str, Any]]
    default: field(default_factory=list)
    description: Negative constraint dicts surfaced to M3B Way UP slots on failure.
  - name: belief_revision
    type: Dict[str, Any]
    default: field(default_factory=dict)
    description: StratifiedMaxSAT or host continuum fallback revision summary from [0_5_0_4].
  - name: mechanical_solution_code
    type: str
    default: ""
    description: Zero-LLM synthesized code produced when mechanical_solvers solved the node.
  - name: mechanical_solver_name
    type: str
    default: ""
    description: Name of the winning mechanical solver when solver_proven is True.
  - name: is_non_crashing_value_mismatch
    type: bool
    default: false
    description: True when execution completed without raising an exception but returned a mismatched value.
  - name: conflict_reports
    type: List[Dict[str, Any]]
    default: field(default_factory=list)
    description: Serialized CONFLICT_FLAGGED_M3B_VS_M3C disagreement records.
  - name: implicated_subnode_refs
    type: List[str]
    default: field(default_factory=list)
    description: Registered @rcg/lab/blame/... references for implicated sub_node helpers.
  - name: m4_llm_calls
    type: int
    default: 0
    description: Count of LLM calls issued during M4 verification; must always equal 0.
  - name: verdict_rcg_ref
    type: str
    default: ""
    description: Committed @rcg/lab/observation/... reference written to ActiveRCGCircuit before dispatch.
  - name: outbound_envelope
    type: Optional[Dict[str, Any]]
    default: null
    description: Validated reference-only RCGReferenceEnvelope dictionary for M2 laboratory_liaison handoff.
outputs:
  name: verdict
  type: LabVerdict
  description: Immutable-by-convention pure M4 verdict record enforcing Write-Before-Send and zero LLM calls.
raises:
  - type: ValueError
    description: Raised when m4_llm_calls != 0, certainty_tier is unknown, structural_only violates < 0.70, or outbound_envelope fails reference-only validation.
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation
    name: dereference_and_validation
    contract: assert_reference_only_envelope
    description: Validates outbound_envelope carries strictly @rcg/... references.
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter
    name: VerdictAndBlameRouter
    contract: stamp_rung0_observation / route_implicated_subnode_blame
    description: Commits RCG artifacts and constructs LabVerdict instances.
```

Phase B target: `Research/pyramid_graph_model/laboratory/blame_and_verdict.py` (compat: `Research/pyramid_graph_model/per_node_lab_verifier.py`).
