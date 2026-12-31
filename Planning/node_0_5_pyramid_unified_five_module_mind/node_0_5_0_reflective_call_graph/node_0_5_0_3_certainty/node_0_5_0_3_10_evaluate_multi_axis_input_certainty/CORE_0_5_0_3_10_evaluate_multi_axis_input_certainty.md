---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.evaluate_multi_axis_input_certainty
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: evaluate_multi_axis_input_certainty
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_10_evaluate_multi_axis_input_certainty/CORE_0_5_0_3_10_evaluate_multi_axis_input_certainty.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_10 — evaluate_multi_axis_input_certainty

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.evaluate_multi_axis_input_certainty
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [certainty](../CORE_0_5_0_3_certainty.md)

## sub_nodes

*(none — leaf node)*

## definition

Master zero-LLM `<1 ms` evaluator combining all 7 orthogonal axes (`direct`, `assoc`, `axiom`, `scope`, `coverage`, `polarity`, `freshness`) over dereferenced `RCGReferenceEnvelope` node targets, `RCGConnector` bindings, and propagated `circuit.received_context` into a calibrated `MultiAxisInputCertainty` profile driving `4D` `attention_gain_v1` across `M1`..`M4`.

## rcg_reads_and_writes

- **Reads:** `source_kind`, `source_node_id`, `focal_node_id`, `ActiveRCGCircuit` (`headers`, `edges`, `received_context`), check/pool metrics, `active_contract_text`, and git commit metadata.
- **Writes:** Returns `MultiAxisInputCertainty` consumed by `TwoRCGBridge.build_active_rcg2_context`, `RCGConnectorRegistry.evaluate_binding_7axis_certainty`, `infer_and_annotate_context_item`, and `PerNodeLabVerifier`.

## algorithm_and_branching

1. Invoke all 7 axis functions deterministically (`0` LLM calls).
2. Compute base `composite_u` and initial `directive`:
   - `axiom_u >= 0.98 or direct_u >= 0.98` -> `max(direct_u, axiom_u)` (Mandatory ground truth).
   - `elif direct_tier == "SOLVER_REFUTED"` -> `max(0.90, direct_u)` (Proven invalidated refutation).
   - `elif assoc_tier == "1-HOP_VERIFIED_PREMISE" and direct_tier != "UNVERIFIED_HYPOTHESIS"` -> `round(0.55 * direct_u + 0.45 * assoc_u, 4)`.
   - `elif direct_tier == "UNVERIFIED_HYPOTHESIS"` -> `round(min(0.38, 0.70 * direct_u + 0.30 * assoc_u), 4)`.
   - `else` -> `round(0.60 * direct_u + 0.30 * assoc_u + 0.10 * axiom_u, 4)`.
3. Clamp `composite_u` to `[0.0, 1.0]`, compute `tri = tri_coupled_certainty(composite_u)`, and initialize `gain = tri.attention_gain` (floored to `1.95` when `direct_u >= 0.98 or axiom_u >= 0.98`; capped at `0.48` when `UNVERIFIED_HYPOTHESIS` and `axiom_u == 0.0`).
4. Apply Axis 4-7 modulations (`LOCAL_CONTRACT_OVERRIDDEN` -> `composite_u <= 0.22`, `gain <= 0.32`; `STALE_UPSTREAM_CONTRACT_CHANGED` -> `composite_u *= 0.45`, `gain <= 0.55`; `VERSION_SPACE_COLLAPSED` -> `composite_u >= 0.96`, `gain in [1.95, 2.25]`; `CONSISTENT_SPARSE` -> `gain <= 1.45`).
5. Apply Axis 6 polarity guards (`HARD_VETO_ONLY`, `CONSTRUCTIVE_PRESCRIPTION` peak `gain >= 2.45`, `FALSIFYING_COUNTEREXAMPLE_VETO`).
6. Project final `certainty_f = stepping_certainty_continuum(composite_u)` and `rung_band = int(rung_band_from_u(composite_u))`, returning `MultiAxisInputCertainty`.

## edge_cases_and_invariants

- **Additive-Free Latency Guarantee:** Executes pure arithmetic, dict lookups, and small regex/set ops in `< 1 ms` with `0` GPU or LLM calls.
- **Override Dominance:** `LOCAL_CONTRACT_OVERRIDDEN` supersedes `axiom_u == 0.98` stdlib priors so out-of-scope rules cannot hijack local behavior.
- **Strict Error-Token Isolation:** Negative/falsifying directives explicitly forbid copying error tokens as target structure.

## design

```yaml
decorator: null
inputs:
  - name: source_kind
    type: str
  - name: source_node_id
    type: str
    default: ""
  - name: focal_node_id
    type: str
    default: ""
  - name: circuit
    type: Optional[ActiveRCGCircuit]
    default: null
  - name: passed_checks
    type: int
    default: 0
  - name: total_checks
    type: int
    default: 0
  - name: verified_rung0
    type: bool
    default: false
  - name: solver_refuted
    type: bool
    default: false
  - name: is_spec_locked
    type: bool
    default: false
  - name: is_solver_proven
    type: bool
    default: false
  - name: is_stdlib_fact
    type: bool
    default: false
  - name: statement_text
    type: str
    default: ""
  - name: active_contract_text
    type: str
    default: ""
  - name: scope_override_conflict
    type: bool
    default: false
  - name: pool_size
    type: int
    default: 0
  - name: boundary_categories_covered
    type: int
    default: 0
  - name: is_exhaustive_proof
    type: bool
    default: false
  - name: evidence_commit_sha
    type: str
    default: ""
  - name: current_commit_sha
    type: str
    default: ""
  - name: upstream_contract_changed
    type: bool
    default: false
outputs:
  - name: certainty
    type: MultiAxisInputCertainty
raises: []
co_nodes:
  - MultiAxisInputCertainty
  - compute_stepping_sine_continuum
  - certainty_to_attention_gain
  - compute_direct_empirical_axis
  - compute_directional_association_axis
  - compute_external_axiom_axis
  - compute_scope_applicability_axis
  - compute_coverage_completeness_axis
  - compute_polarity_axis
  - compute_temporal_freshness_axis
sub_nodes: []
```

**Python Signature:**
```python
def evaluate_multi_axis_input_certainty(
    source_kind: str,
    *,
    source_node_id: str = "",
    focal_node_id: str = "",
    circuit: Optional[ActiveRCGCircuit] = None,
    passed_checks: int = 0,
    total_checks: int = 0,
    verified_rung0: bool = False,
    solver_refuted: bool = False,
    is_spec_locked: bool = False,
    is_solver_proven: bool = False,
    is_stdlib_fact: bool = False,
    statement_text: str = "",
    active_contract_text: str = "",
    scope_override_conflict: bool = False,
    pool_size: int = 0,
    boundary_categories_covered: int = 0,
    is_exhaustive_proof: bool = False,
    evidence_commit_sha: str = "",
    current_commit_sha: str = "",
    upstream_contract_changed: bool = False,
) -> MultiAxisInputCertainty:
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
