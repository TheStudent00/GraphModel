---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: certainty
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/CORE_0_5_0_3_certainty.md
super_node:
    name: reflective_call_graph
    path: ../CORE_0_5_0_reflective_call_graph.md
sub_nodes:
    - name: MultiAxisInputCertainty
      path: node_0_5_0_3_0_MultiAxisInputCertainty/CORE_0_5_0_3_0_MultiAxisInputCertainty.md
    - name: compute_stepping_sine_continuum
      path: node_0_5_0_3_1_compute_stepping_sine_continuum/CORE_0_5_0_3_1_compute_stepping_sine_continuum.md
    - name: certainty_to_attention_gain
      path: node_0_5_0_3_2_certainty_to_attention_gain/CORE_0_5_0_3_2_certainty_to_attention_gain.md
    - name: compute_direct_empirical_axis
      path: node_0_5_0_3_3_compute_direct_empirical_axis/CORE_0_5_0_3_3_compute_direct_empirical_axis.md
    - name: compute_directional_association_axis
      path: node_0_5_0_3_4_compute_directional_association_axis/CORE_0_5_0_3_4_compute_directional_association_axis.md
    - name: compute_external_axiom_axis
      path: node_0_5_0_3_5_compute_external_axiom_axis/CORE_0_5_0_3_5_compute_external_axiom_axis.md
    - name: compute_scope_applicability_axis
      path: node_0_5_0_3_6_compute_scope_applicability_axis/CORE_0_5_0_3_6_compute_scope_applicability_axis.md
    - name: compute_coverage_completeness_axis
      path: node_0_5_0_3_7_compute_coverage_completeness_axis/CORE_0_5_0_3_7_compute_coverage_completeness_axis.md
    - name: compute_polarity_axis
      path: node_0_5_0_3_8_compute_polarity_axis/CORE_0_5_0_3_8_compute_polarity_axis.md
    - name: compute_temporal_freshness_axis
      path: node_0_5_0_3_9_compute_temporal_freshness_axis/CORE_0_5_0_3_9_compute_temporal_freshness_axis.md
    - name: evaluate_multi_axis_input_certainty
      path: node_0_5_0_3_10_evaluate_multi_axis_input_certainty/CORE_0_5_0_3_10_evaluate_multi_axis_input_certainty.md
    - name: annotate_slot_certainty_directive
      path: node_0_5_0_3_11_annotate_slot_certainty_directive/CORE_0_5_0_3_11_annotate_slot_certainty_directive.md
---

# CORE 0_5_0_3 — certainty

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reflective_call_graph](../CORE_0_5_0_reflective_call_graph.md)

## sub_nodes

- [MultiAxisInputCertainty](node_0_5_0_3_0_MultiAxisInputCertainty/CORE_0_5_0_3_0_MultiAxisInputCertainty.md) — Full 21-field `@dataclass` capturing the deterministic 7-axis mechanical certainty profile for a single `Reflective Call Graph` evidence item, dereferenced `RCGReferenceEnvelope` target, `RCGConnector` binding, or `circuit.received_context` entry.
- [compute_stepping_sine_continuum](node_0_5_0_3_1_compute_stepping_sine_continuum/CORE_0_5_0_3_1_compute_stepping_sine_continuum.md) — Projects raw composite certainty $u \in [0, 1]$ through the smooth, strictly monotonic stepping-sine continuum $f(u) = u - \frac{\alpha}{2\pi N}\sin(2\pi N u)$ ($0 \le \alpha < 1$, default $\alpha = 0.65$, $N = 4$), alongside its analytic derivative `continuum_derivative(u, alpha=0.65, num_rungs=4)` ($f'(u) = 1 - \alpha\cos(2\pi N u) \ge 1 - \alpha > 0$) and priority-band shorthand `rung_band_from_u(u)` (`Rung 0..3`).
- [certainty_to_attention_gain](node_0_5_0_3_2_certainty_to_attention_gain/CORE_0_5_0_3_2_certainty_to_attention_gain.md) — Projects smooth continuum certainty `certainty_f`, together with axis polarity (`polarity_tier`), scope override, freshness, coverage, and falsification flags into calibrated `attention_gain_v1` scalar gains and `4D` additive log-gain KV mask weights (`log_gain = ln(gain)`).
- [compute_direct_empirical_axis](node_0_5_0_3_3_compute_direct_empirical_axis/CORE_0_5_0_3_3_compute_direct_empirical_axis.md) — Axis 1 (`DIRECT`) deterministic evaluator mapping `source_kind` and sandbox/solver check counts `(passed_checks, total_checks)` to `(direct_u, direct_tier)`.
- [compute_directional_association_axis](node_0_5_0_3_4_compute_directional_association_axis/CORE_0_5_0_3_4_compute_directional_association_axis.md) — Axis 2 (`ASSOC`) deterministic evaluator computing graph-association support around `anchor_id = source_node_id or focal_node_id` over `ActiveRCGCircuit` edges (`sub_node_of`, `co_node_of`, `verifies`, `calls`, `depends_on`, `data_for`, plus `falsifies`).
- [compute_external_axiom_axis](node_0_5_0_3_5_compute_external_axiom_axis/CORE_0_5_0_3_5_compute_external_axiom_axis.md) — Axis 3 (`AXIOM`) deterministic evaluator scoring external grounded axioms: locked specification contracts (`LOCKED_SPEC_AXIOM = 1.00`), mechanical solver proofs (`PROVABLE_SOLVER_SOLUTION = 1.00`), and verified standard-library facts (`VERIFIED_STDLIB_FACT = 0.98`), returning `(0.00, "NONE")` for empirical, partial, or unverified items.
- [compute_scope_applicability_axis](node_0_5_0_3_6_compute_scope_applicability_axis/CORE_0_5_0_3_6_compute_scope_applicability_axis.md) — Axis 4 (`SCOPE`) deterministic evaluator checking whether an evidence item or prior rule applies within the focal node's local `Rung 1` contract scope (`active_contract_text`).
- [compute_coverage_completeness_axis](node_0_5_0_3_7_compute_coverage_completeness_axis/CORE_0_5_0_3_7_compute_coverage_completeness_axis.md) — Axis 5 (`COV`) deterministic evaluator quantifying verification depth from `passed_checks`, `total_checks`, `pool_size`, `boundary_categories_covered`, and `is_exhaustive_proof`.
- [compute_polarity_axis](node_0_5_0_3_8_compute_polarity_axis/CORE_0_5_0_3_8_compute_polarity_axis.md) — Axis 6 (`POLARITY`) deterministic evaluator separating constructive prescriptions (`+1.00`) from hard negative constraints/refutations (`-1.00`), falsifying empirical counterexamples (`-0.85`), and neutral advisory hypotheses (`0.00`), preventing synthesis from copying error-output tokens as target behavior.
- [compute_temporal_freshness_axis](node_0_5_0_3_9_compute_temporal_freshness_axis/CORE_0_5_0_3_9_compute_temporal_freshness_axis.md) — Axis 7 (`FRESH`) deterministic evaluator checking whether an evidence item's `evidence_commit_sha` matches `current_commit_sha` and whether any upstream `co-node` contract mutated since verification (`upstream_contract_changed` or `WarmHeader.metadata` `contract_mutated_since_verify` / `upstream_contract_changed`), flagging stale nodes (`0.32`) for re-evaluation.
- [evaluate_multi_axis_input_certainty](node_0_5_0_3_10_evaluate_multi_axis_input_certainty/CORE_0_5_0_3_10_evaluate_multi_axis_input_certainty.md) — Master zero-LLM `<1 ms` evaluator combining all 7 orthogonal axes (`direct`, `assoc`, `axiom`, `scope`, `coverage`, `polarity`, `freshness`) over dereferenced `RCGReferenceEnvelope` node targets, `RCGConnector` bindings, and propagated `circuit.received_context` into a calibrated `MultiAxisInputCertainty` profile driving `4D` `attention_gain_v1` across `M1`..`M4`.
- [annotate_slot_certainty_directive](node_0_5_0_3_11_annotate_slot_certainty_directive/CORE_0_5_0_3_11_annotate_slot_certainty_directive.md) — Deterministic statement framing and idempotent context-slot annotation helper group uniting `plain_english_reliability_label`, `format_certainty_structured_header` (Python telemetry `[CERTAINTY | ...]`), `format_certainty_annotated_statement` (plain-English LLM header `[<label>]`), `strip_certainty_header`, and `infer_and_annotate_context_item`.

## definition

Deterministic zero-LLM 7-axis mechanical input-certainty engine (`Research/pyramid_graph_model/rcg/certainty.py`; compat `rcg_input_certainty.py`). Scores dereferenced `RCGReferenceEnvelope` node targets, typed `RCGConnector` bindings, and multi-hop propagated `circuit.received_context` across 7 orthogonal axes in under `1 ms`, projects composite certainty through the smooth strictly monotonic stepping-sine continuum, and writes both plain-English provenance directives and `4D` `attention_gain_v1` KV weights across `M1`..`M4`.

## rcg_reads_and_writes

- **Reads:** Dereferenced `RCGReferenceEnvelope` targets (`[0_5_0_0]`), typed `RCGConnector` / `ConnectorBinding` rows (`[0_5_0_1]`), `ActiveRCGCircuit` (`headers`, `edges`, `received_context` in `[0_5_0_2]`), `M4` `CallableProfile` / `BehavioralVerificationResult` (`[0_5_3_2]`), and `TwoRCGBridge.current_commit_sha`.
- **Writes:** Produces `MultiAxisInputCertainty` telemetry, plain-English reliability headers (`plain_english_reliability_label`), calibrated `attention_gain_v1` `4D` additive log-gain KV weights (`log_gain <= 0.0` for falsified/refuted priors), and priority inputs for `belief_revision` (`[0_5_0_4]`).

## algorithm_and_branching

1. Score each context item, node target, or connector binding across 7 orthogonal zero-LLM axes (`direct`, `assoc`, `axiom`, `scope`, `coverage`, `polarity`, `freshness`) in `evaluate_multi_axis_input_certainty` (`< 1 ms`).
2. Compose `composite_u in [0.0, 1.0]` with `Scope` override and `Freshness` staleness damping, plus `Coverage` collapse promotion or sparse capping.
3. Project `composite_u` through `compute_stepping_sine_continuum` ($f(u) = u - \frac{\alpha}{2\pi N}\sin(2\pi N u)$, $f'(u) \ge 1 - \alpha > 0$) and `certainty_to_attention_gain` into calibrated `4D` `attention_gain_v1` weights.
4. Frame LLM-facing statements idempotently via `annotate_slot_certainty_directive` using the 9 plain-English reliability labels and strict lexical purity.

## edge_cases_and_invariants

- **Zero-LLM & Strict Monotonicity:** Issues `0` LLM calls; `alpha` is clamped to `[0.0, 0.99]` so $f'(u) > 0$ everywhere.
- **Honest `structural-only` Separation:** Syntax-only or `partial_sub_node` checks stay bounded strictly `< 0.70` (`0.60`), never masquerading as `Rung 0` (`>= 0.875`).
- **Plain-English Interface Key Alignment:** Preserves `related_signature`, `related_contract`, `purpose`, `required_helper_calls`, and `shared_interfaces` overlap matching across `M3A`/`M3B`.
- **Falsified / Out-of-Scope Safety:** Falsified priors clamp `log_gain <= 0.0`; `LOCAL_CONTRACT_OVERRIDDEN` damps out-of-scope attractors (`<= 0.22` / `gain <= 0.32`).

## design

```yaml
sub_nodes:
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
  - evaluate_multi_axis_input_certainty
  - annotate_slot_certainty_directive
co_nodes:
  - node
  - connector
  - active_circuit
  - belief_revision
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
