---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.build_way_up_context_slots
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: build_way_up_context_slots
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_1_m3b_code_building_and_repair/node_0_5_4_2_1_0_M3BTodoDepthPyramid/node_0_5_4_2_1_0_0_build_way_up_context_slots/CORE_0_5_4_2_1_0_0_build_way_up_context_slots.md
super_node:
    name: M3BTodoDepthPyramid
    path: ../CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_1_0_0 — build_way_up_context_slots

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.build_way_up_context_slots
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M3BTodoDepthPyramid](../CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

`Way UP` context-slot builder for `M3BTodoDepthPyramid` (`build_way_up_context_slots`, grounding `build_candidate_context_sections`). Receives an `implementation_liaison` `RCGReferenceEnvelope`, validates it via `assert_reference_only_envelope`, dereferences `@rcg/...` IDs in `O(1)` through `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) and `ActiveRCGCircuit` (`[0_5_0_2]`), builds `Section 0` (target `node` contract, `1`-hop `co-node` stubs, and `required_helper_calls`), and pairs it against 7-axis certainty-annotated candidate context slots (`received_context`, `M1` verbatim data artifacts, `M4` witnesses, `CallableProfile`s, `NegativeConstraint`s, advisory `M3A` diagnoses) mapped to `4D` `attention_gain_v1` weights (`[0_5_0_3]`).

## signature_and_data_shapes

```python
def build_way_up_context_slots(
    self,
    envelope: RCGReferenceEnvelope,
    bridge: TwoRCGBridge,
    *,
    extra_context_sections: Sequence[str] = (),
    direct_sub_nodes: Sequence[Any] = (),
    one_hop_conode_stubs: Sequence[str] = (),
    failure_witnesses: Sequence[str] = (),
) -> Tuple[str, List[str], Dict[str, float]]:
    ...
```
- `envelope`: Validated `RCGReferenceEnvelope` pointing to target `node` (`target_ref`) and connected `@rcg/...` refs (`ref_ids`).
- `bridge`: `TwoRCGBridge` instance providing `dereference_rcg_refs` and `.circuit` (`ActiveRCGCircuit`).
- Return tuple: `(section_0, annotated_sections, slot_attention_gains)` where `section_0` anchors the `anchor_3d` `LosslessMultiBasisPyramid`, `annotated_sections` carry `[DIRECT=...]` / `[ASSOCIATIVE=...]` 7-axis certainty headers, and `slot_attention_gains` maps slot/handle keys to calibrated `4D` KV `attention_gain_v1` floats.

## rcg_reads_and_writes

- **Reads (`O(1)` Hub Dereference):** Calls `assert_reference_only_envelope(envelope, bridge=bridge)` and `bridge.dereference_rcg_refs(envelope.all_refs())` to pull target `OntologyNodeSpec` / `PlanPlanNodeSpec`, `1`-hop `co-node` contracts, `circuit.headers` metadata (`callable_profiles`, `partial_sub_nodes`, `negative_constraints`, `diagnoses`, `failure_witnesses`), `circuit._load_deep_for_node(...)`, `neg::*` / `neg::diag::*` falsifiers, and `ActiveRCGCircuit.received_context` (`inherited_callable_profiles`, `inherited_negatives`, `inherited_contracts`, `inherited_partials`, `tension_delta`).
- **Writes:** Stores computed `MultiAxisInputCertainty` objects on `self._last_section_certainties` and persists slot certainty/attention-gain annotations onto the target Hub header when requested.

## algorithm_and_branching

1. **Dereference & Target Extraction:** Assert envelope validity and dereference `envelope.all_refs()` in `O(1)` via `bridge.dereference_rcg_refs`. Determine target exception status (`_is_exception_node_spec`) and signature.
2. **Assemble `Section 0` Anchor:** Concatenate `TARGET <name> (<kind>)`, `signature`, `purpose`, sorted `related_contracts` (`_format_co_node_contract_entry`), and `required_helper_calls` for non-leaf composers.
3. **Collect 7-Axis Candidate Slots (`Sections 1..K`):** Deduplicate items via `seen_telemetry` across: `co-node` contracts, `1`-hop stubs, `M1` isolated `@rcg/input_analysis/data/*` verbatim artifacts, `circuit` header profiles/constraints/diagnoses/deep snapshots, `neg::*` falsifiers, `circuit.received_context` propagated payloads (including `RCGCircuitTension` when `tension_delta > 0`), and `failure_witnesses`.
4. **7-Axis Certainty & `4D` `attention_gain_v1` Mapping:** Score every `(raw_txt, default_source_kind)` against `active_contract_text=section_0` via `infer_and_annotate_context_item` (`[0_5_0_3]`), producing `MultiAxisInputCertainty` (`composite_u`, `attention_gain` mapped through the stepping-sine continuum), sanitized via `sanitize_planplan_text` with zero socio-familial terms.

## edge_cases_and_invariants

- **Zero Raw-Dict Bypass:** Refuses raw unreferenced dicts in place of `RCGReferenceEnvelope`.
- **`co-node` Contract Floor:** `co-node` contract slots (`conode_contract`) never damp below gain `1.0` during `Way UP` `anchor_3d` gating so producer/consumer interfaces stay intact.
- **Advisory vs. Empirical Separation:** `neg::diag::*` entries are tagged `M3ADiagnosis` (`DIRECT=0.30`) while `M4` witnesses carry `lab_counterexample` (`Rung 0` / `DIRECT=1.00`), preventing speculative priors from outranking observed test failures.

## design

```yaml
inputs:
  - name: self
    type: M3BTodoDepthPyramid
    description: "Active M3B engine instance."
  - name: envelope
    type: RCGReferenceEnvelope
    description: "Reference-only dispatch from implementation_liaison citing target node and supporting @rcg/... URIs."
  - name: bridge
    type: TwoRCGBridge
    description: "Central Active RCG Hub bridge providing O(1) dereference_rcg_refs and ActiveRCGCircuit access."
  - name: extra_context_sections
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Additional spec axiom strings resolved from dereferenced M1 section handles."
  - name: direct_sub_nodes
    type: Sequence[Any]
    default: "()"
    kw_only: true
    description: "Direct sub_nodes required to be called by a composer node."
  - name: one_hop_conode_stubs
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "1-hop co-node callable stubs for interface alignment."
  - name: failure_witnesses
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Observed M4 counterexamples resolved from @rcg/... failure URIs."
outputs:
  name: way_up_slots
  type: "Tuple[str, List[str], Dict[str, float]]"
  description: "Section 0 anchor text, 7-axis certainty-annotated Sections 1..K, and 4D attention_gain_v1 map."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if envelope fails assert_reference_only_envelope or references unregistered URIs."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.dereference_envelope_bundle
    name: dereference_envelope_bundle
    contract: "Resolves inbound RCGReferenceEnvelope URIs via TwoRCGBridge.dereference_rcg_refs in O(1)."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
    name: certainty
    contract: "Scores candidate context slots across 7 orthogonal axes and maps scores to 4D attention_gain_v1."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py` (`M3BTodoDepthPyramid.build_way_up_context_slots`).
