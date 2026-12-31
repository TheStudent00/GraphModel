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

- [MultiAxisInputCertainty](node_0_5_0_3_0_MultiAxisInputCertainty/CORE_0_5_0_3_0_MultiAxisInputCertainty.md) — code (class) — 21-field dataclass encoding the 7 orthogonal mechanical certainty axes, smooth continuum score, 4D KV gain, rung band, and action directive.
- [compute_stepping_sine_continuum](node_0_5_0_3_1_compute_stepping_sine_continuum/CORE_0_5_0_3_1_compute_stepping_sine_continuum.md) — code (function) — Strictly monotonic stepping-sine continuum f(u), analytic derivative f'(u), and Rung 0..3 priority-band shorthand.
- [certainty_to_attention_gain](node_0_5_0_3_2_certainty_to_attention_gain/CORE_0_5_0_3_2_certainty_to_attention_gain.md) — code (function) — Maps smooth certainty_f plus polarity and falsification flags into calibrated 4D additive log-gain KV weights (attention_gain_v1).
- [compute_direct_empirical_axis](node_0_5_0_3_3_compute_direct_empirical_axis/CORE_0_5_0_3_3_compute_direct_empirical_axis.md) — code (function) — Axis 1: scores empirical lab proofs (Rung 0 DIRECT=1.00), Beta-posterior partial checks, structural-only (<0.70), advisory M3A (0.30), and refutations.
- [compute_directional_association_axis](node_0_5_0_3_4_compute_directional_association_axis/CORE_0_5_0_3_4_compute_directional_association_axis.md) — code (function) — Axis 2: shortest-path BFS hop decay (hop_decay=0.82) over ActiveRCGCircuit structural/dependency edges and upstream falsifier penalty.
- [compute_external_axiom_axis](node_0_5_0_3_5_compute_external_axiom_axis/CORE_0_5_0_3_5_compute_external_axiom_axis.md) — code (function) — Axis 3: scores spec-locked contracts (1.00), solver-proven theorems (1.00), and verified stdlib facts (0.98).
- [compute_scope_applicability_axis](node_0_5_0_3_6_compute_scope_applicability_axis/CORE_0_5_0_3_6_compute_scope_applicability_axis.md) — code (function) — Axis 4: identifier/contract overlap, plain-English key alignment, and scope_override_conflict damping preventing out-of-scope attractor lock.
- [compute_coverage_completeness_axis](node_0_5_0_3_7_compute_coverage_completeness_axis/CORE_0_5_0_3_7_compute_coverage_completeness_axis.md) — code (function) — Axis 5: evaluates passed_checks/total_checks, pool_size, boundary_categories_covered, and is_exhaustive_proof to separate sparse checks from boundary collapse.
- [compute_polarity_axis](node_0_5_0_3_8_compute_polarity_axis/CORE_0_5_0_3_8_compute_polarity_axis.md) — code (function) — Axis 6: separates constructive prescriptions (+1.0) from hard negative vetoes (-1.0) and counterexample vetoes (-0.85).
- [compute_temporal_freshness_axis](node_0_5_0_3_9_compute_temporal_freshness_axis/CORE_0_5_0_3_9_compute_temporal_freshness_axis.md) — code (function) — Axis 7: evaluates git commit SHA freshness and upstream_contract_changed / contract_mutated_since_verify staleness damping.
- [evaluate_multi_axis_input_certainty](node_0_5_0_3_10_evaluate_multi_axis_input_certainty/CORE_0_5_0_3_10_evaluate_multi_axis_input_certainty.md) — code (function) — Master <1 ms zero-LLM composition combining all 7 axes into composite_u, certainty_f, attention_gain, rung_band, and action_directive.
- [annotate_slot_certainty_directive](node_0_5_0_3_11_annotate_slot_certainty_directive/CORE_0_5_0_3_11_annotate_slot_certainty_directive.md) — code (function) — Plain-English reliability labeler and idempotent context slot annotator (plain_english_reliability_label, format/strip certainty headers, infer_and_annotate_context_item).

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
