---
id: graph_model.pyramid_unified_five_module_mind.rcg_input_certainty
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: rcg_input_certainty
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_6_rcg_input_certainty/CORE_0_5_6_rcg_input_certainty.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: evaluate_multi_axis_input_certainty
      designation: code (function)
      in_file: true
    - name: compute_stepping_sine_continuum
      designation: code (function)
      in_file: true
    - name: annotate_slot_certainty_directive
      designation: code (function)
      in_file: true
    - name: certainty_to_attention_gain
      designation: code (function)
      in_file: true
---

# CORE 0_5_6 — rcg_input_certainty

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.rcg_input_certainty
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- evaluate_multi_axis_input_certainty — code (function) *(has_core: false)*
- compute_stepping_sine_continuum — code (function) *(has_core: false)*
- annotate_slot_certainty_directive — code (function) *(has_core: false)*
- certainty_to_attention_gain — code (function) *(has_core: false)*

## definition

Deterministic zero-LLM 7-axis mechanical input-certainty engine (`Research/pyramid_graph_model/rcg_input_certainty.py`), serving as the **certainty-weighting pillar of the Central Active RCG Hub** alongside `[0_5_1]` (`two_rcg_bridge`) and `[0_5_9]` (`rcg_connectors_and_active_circuit`). Applies uniformly to dereferenced `RCGReferenceEnvelope` node targets (resolved via `TwoRCGBridge.dereference_rcg_refs`), their typed `RCGConnector` bindings (`[0_5_9]`), multi-hop propagated `circuit.received_context`, incoming specification axioms, `co-node` contracts, `M4` Laboratory witnesses, solver profiles, and RCG notes across 7 orthogonal axes in under `1 ms`, projects composite scores through the smooth strictly monotonic stepping-sine continuum, and writes both explicit plain-English provenance directives and 4D `attention_gain_v1` KV weights across `M1`, `M2`, `M3A`, `M3B`, `M3C`, and `M4`.

## contracts_and_invariants

1. **Central Active RCG Hub Read/Write Contract (`[0_5_6]` Pillar):** Alongside `[0_5_1]` (`two_rcg_bridge`) and `[0_5_9]` (`rcg_connectors_and_active_circuit`), `[0_5_6]` evaluates dereferenced `RCGReferenceEnvelope` node targets, their typed `RCGConnector` bindings (`[0_5_9]`), and multi-hop propagated `circuit.received_context` entries from the active RCG, and writes deterministic certainty scores, provenance directives, and 4D `attention_gain_v1` KV weights back into the RCG prior to `attention_gain_v1` mapping across `M1`, `M2`, `M3A`, `M3B`, `M3C`, and `M4`.
2. **7 Orthogonal Mechanical Axes (`0` LLM Calls):** Deterministically scores `direct_empirical_axis`, `directional_association_axis`, `external_axiom_axis`, `scope_applicability_axis` (preventing out-of-scope attractor lock), `coverage_completeness_axis` (separating sparse happy-path checks from boundary exhaustion), `polarity_axis` (separating constructive truth from hard vetoes), and `temporal_freshness_axis` (checking git-commit and upstream `co-node` contract freshness) uniformly across dereferenced `RCGReferenceEnvelope` node targets, `RCGConnector` bindings, and propagated `circuit.received_context`.
3. **Smooth Monotonic Stepping-Sine Continuum:** Maps composite certainty $u \in [0, 1]$ through $f(u) = u - \frac{\alpha}{2\pi N}\sin(2\pi N u)$ ($0 \le \alpha < 1$, $f'(u) = 1 - \alpha\cos(2\pi N u) \ge 1 - \alpha > 0$) into continuous stiffness weights and 4D `attention_gain_v1` scaling across `M1`, `M2`, `M3A`, `M3B`, `M3C`, and `M4`, keeping `Rung 0`..`Rung 3` purely as human priority-band shorthand.
4. **Plain-English Interface Key Alignment:** Recognizes all plain-English interface keys emitted by `M3A` and `M3B` (`related_signature`, `related_contract`, `purpose`, `required_helper_calls`, `shared_interfaces`) alongside legacy aliases so jargon removal never degrades scope-applicability or contract-coverage scoring.
5. **Honest Structural vs. Behavioral Certainty Mapping:** Distinguishes full behavioral empirical verification (`Rung 0` / high certainty) from syntax-only structural checks (bounded to a lower structural certainty tier) so unverified code cannot mask downstream failures.

## design

```yaml
inline:
  evaluate_multi_axis_input_certainty:
    description: evaluate_multi_axis_input_certainty (code (function)) defined inside rcg_input_certainty.
  compute_stepping_sine_continuum:
    description: compute_stepping_sine_continuum (code (function)) defined inside rcg_input_certainty.
  annotate_slot_certainty_directive:
    description: annotate_slot_certainty_directive (code (function)) defined inside rcg_input_certainty.
  certainty_to_attention_gain:
    description: certainty_to_attention_gain (code (function)) defined inside rcg_input_certainty.
```
