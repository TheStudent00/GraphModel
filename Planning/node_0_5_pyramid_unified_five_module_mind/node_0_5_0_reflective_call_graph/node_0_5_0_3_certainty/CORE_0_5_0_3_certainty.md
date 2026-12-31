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
    - name: evaluate_multi_axis_input_certainty
      designation: code (function)
      has_core: false
    - name: compute_stepping_sine_continuum
      designation: code (function)
      has_core: false
    - name: annotate_slot_certainty_directive
      designation: code (function)
      has_core: false
    - name: certainty_to_attention_gain
      designation: code (function)
      has_core: false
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

- evaluate_multi_axis_input_certainty — code (function) *(has_core: false)*
- compute_stepping_sine_continuum — code (function) *(has_core: false)*
- annotate_slot_certainty_directive — code (function) *(has_core: false)*
- certainty_to_attention_gain — code (function) *(has_core: false)*

## definition

Deterministic zero-LLM 7-axis mechanical input-certainty engine (`Research/pyramid_graph_model/rcg/certainty.py`; compat `rcg_input_certainty.py`). Scores dereferenced `RCGReferenceEnvelope` node targets, typed `RCGConnector` bindings, and multi-hop propagated `circuit.received_context` across 7 orthogonal axes in under `1 ms`, projects composite certainty through the smooth strictly monotonic stepping-sine continuum, and writes both plain-English provenance directives and `4D` `attention_gain_v1` KV weights across `M1`..`M4`.

## contracts_and_invariants

1. **Central Active `RCG` Hub Certainty Pillar (`0` LLM Calls):** Evaluates dereferenced `RCGReferenceEnvelope` node targets (`[0_5_0_0]`), their typed `RCGConnector` bindings (`[0_5_0_1]`), and multi-hop propagated `circuit.received_context` entries (`[0_5_0_2]`), writing deterministic certainty scores, provenance directives, and `4D` `attention_gain_v1` KV weights back into the active RCG before attention-gain mapping across `M1`, `M2`, `M3A`, `M3B`, `M3C`, and `M4`.
2. **7 Orthogonal Mechanical Axes:** Deterministically scores `direct_empirical_axis`, `directional_association_axis`, `external_axiom_axis`, `scope_applicability_axis` (preventing out-of-scope attractor lock), `coverage_completeness_axis` (separating sparse happy-path checks from boundary exhaustion), `polarity_axis` (separating constructive truth from hard vetoes), and `temporal_freshness_axis` (checking git-commit and upstream `co-node` contract freshness).
3. **Smooth Monotonic Stepping-Sine Continuum:** Maps composite certainty $u \in [0, 1]$ through $f(u) = u - \frac{\alpha}{2\pi N}\sin(2\pi N u)$ ($0 \le \alpha < 1$, $f'(u) = 1 - \alpha\cos(2\pi N u) \ge 1 - \alpha > 0$) into continuous stiffness weights and `4D` `attention_gain_v1` scaling, keeping `Rung 0`..`Rung 3` purely as human priority-band shorthand.
4. **Plain-English Interface Key Alignment:** Recognizes all plain-English interface keys emitted by `M3A` and `M3B` (`related_signature`, `related_contract`, `purpose`, `required_helper_calls`, `shared_interfaces`) alongside legacy aliases so jargon removal never degrades scope-applicability or coverage scoring.
5. **Honest Structural vs. Behavioral Certainty Mapping:** Distinguishes full behavioral empirical verification (`Rung 0` / high certainty) from syntax-only structural checks (bounded to `<0.70` structural tier) so unverified code cannot mask downstream failures.

## co_node_boundaries

- **Upstream Premises:** Dereferenced nodes (`[0_5_0_0]`), connector bindings (`[0_5_0_1]`), propagated `circuit.received_context` (`[0_5_0_2]`), and `Rung 0` empirical witnesses (`[0_5_3_2]`).
- **Co-Nodes:** Provides calibrated certainty weights to `belief_revision` (`[0_5_0_4]`) and `core` (`[0_5_2_1]`).
- **Downstream Dependents:** Drives `4D` `attention_gain_v1` KV weighting across `M1`, `M2`, `M3A`, `M3B`, `M3C`, and `M4` (`[0_5_4]`).

## design

```yaml
inline:
  evaluate_multi_axis_input_certainty:
    designation: code (function)
    description: "Scores dereferenced node targets, connector bindings, and received_context across 7 orthogonal deterministic certainty axes in under 1 ms."
  compute_stepping_sine_continuum:
    designation: code (function)
    description: "Projects composite certainty u in [0, 1] through the smooth strictly monotonic stepping-sine continuum f(u)."
  annotate_slot_certainty_directive:
    designation: code (function)
    description: "Emits plain-English provenance and reliability directives distinguishing Rung 0 truth, foundational axioms, structural-only checks, and drafts."
  certainty_to_attention_gain:
    designation: code (function)
    description: "Maps smooth stepping-sine certainty scores to calibrated 4D additive log-gain KV weights (attention_gain_v1)."
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
