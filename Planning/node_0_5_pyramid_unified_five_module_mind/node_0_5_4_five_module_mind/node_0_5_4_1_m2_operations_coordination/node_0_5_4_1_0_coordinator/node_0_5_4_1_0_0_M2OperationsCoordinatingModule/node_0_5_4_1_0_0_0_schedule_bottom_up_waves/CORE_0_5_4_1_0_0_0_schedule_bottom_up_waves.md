---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.schedule_bottom_up_waves
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: schedule_bottom_up_waves
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_0_coordinator/node_0_5_4_1_0_0_M2OperationsCoordinatingModule/node_0_5_4_1_0_0_0_schedule_bottom_up_waves/CORE_0_5_4_1_0_0_0_schedule_bottom_up_waves.md
super_node:
    name: M2OperationsCoordinatingModule
    path: ../CORE_0_5_4_1_0_0_M2OperationsCoordinatingModule.md
sub_nodes: []
---

# CORE 0_5_4_1_0_0_0 — schedule_bottom_up_waves

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.schedule_bottom_up_waves
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M2OperationsCoordinatingModule](../CORE_0_5_4_1_0_0_M2OperationsCoordinatingModule.md)

## sub_nodes

*(none — leaf node)*

## definition

Topological bottom-up wave scheduler on `M2OperationsCoordinatingModule` (`Research/pyramid_graph_model/mind/m2/coordinator.py`; grounded in `compute_bottom_up_waves` at `m3a_two_pass_ontology_pyramid.py:1331` and `select_repair_target_respecting_shield` at `per_node_lab_verifier.py`). Reads `depends_on`, `sub_node_of`, and `blames_sub_node` connectors inside `ActiveRCGCircuit`, schedules atomic leaf `sub_node`s before integrating `super_node` callers, and pulls blamed culprit `sub_node`s to the head of the active repair queue while shielding already-verified nodes.

## signature_and_data_shapes

```python
def schedule_bottom_up_waves(
    self,
    bridge: TwoRCGBridge,
    target_ref: str,
    *,
    include_verified: bool = False,
) -> Dict[str, Any]:
    ...
```

- **Return Structure:** `{"waves": List[List[str]], "blame_priority_refs": List[str], "shielded_refs": List[str], "open_conflict_refs": List[str], "pending_refs": List[str]}` where every element is a canonical `@rcg/...` URI registered in `bridge.circuit.headers`.

## rcg_reads_and_writes

- **Reads:** Dereferences `target_ref` and reachable subgraphs via `bridge.dereference_rcg_refs(...)` (`O(1)`), reads `bridge.circuit.headers` (`status`, `certainty`, `is_sacred_rung0`, `metadata["verified_rung0"]`), and inspects `bridge.connector_registry` bindings for `depends_on`, `sub_node_of`, `produces_input_for_conode`, `blames_sub_node`, and `CONFLICT_FLAGGED_M3B_VS_M3C` conflict edges.
- **Writes:** Returns deterministic wave plan consumed by `update_ops_rcg_state` to persist `@rcg/ops/wave_queue` (zero direct circuit mutation here so scheduling stays pure and side-effect free).

## algorithm_and_branching

1. **Subgraph Discovery & Shield Partitioning:** Traverse `sub_node_of` and `depends_on` bindings rooted at `target_ref` in `bridge.circuit`. Mark any node whose header holds `is_sacred_rung0 == True` or `status == "solved"` with `certainty >= 0.99` and zero incoming unacknowledged `blames_sub_node` edges as `shielded_refs` (unless `include_verified=True`).
2. **Blame-First Culprit Extraction:** Query active `blames_sub_node` edges emitted by `M4` (`[0_5_3_2]`). For every blamed node `b_ref`:
   - If `b_ref` is NOT shielded by a valid `Rung 0` pass without traced failure frames, add `b_ref` to `blame_priority_refs`.
   - If `b_ref` IS shielded (`certainty >= 0.99` and zero traced failure frames in `b_ref`), keep `b_ref` shielded and escalate blame up to the faulting caller `super_node` instead of overwriting verified leaves.
3. **Conflict Queue Inspection:** Collect open `CONFLICT_FLAGGED_M3B_VS_M3C` pointers attached to any node in the active subgraph into `open_conflict_refs` so `implementation_liaison` can dispatch adjudication or repair prior to `M5` settlement.
4. **Longest-Path Topological Layering:** Build predecessor sets `preds[nid]` from `sub_node_of` (sub-nodes precede `super_node`), `depends_on` (callees precede callers), and `produces_input_for_conode` (producers precede consumers), placing exception definitions ahead of non-exception leaves. Compute iterative layer heights `layer[nid] = 1 + max(layer[p] for p in preds[nid])` bounded by `len(nodes) + 1` iterations; break cycles deterministically by raising `ValueError("Cyclic RCG dependency detected")` if `layer[nid]` exceeds `len(nodes)`.
5. **Wave Packing:** Group `pending_refs` by ascending `layer[nid]`, sorting nodes within each wave so `blame_priority_refs` precede normal open leaves and `open_conflict_refs` follow immediately.

## edge_cases_and_invariants

- **Verified Shield Protection:** Nodes proven at `Rung 0` with no traced error frames are never scheduled into repair waves, eliminating catastrophic rewrites of working leaf functions.
- **Cycle Safety:** Any directed cycle in `depends_on` or `sub_node_of` fails loudly instead of looping infinitely.
- **Pure Scheduling:** Performs `0` LLM calls and `0` GPU encodes; deterministic across identical `ActiveRCGCircuit` snapshots.

## design

```yaml
inputs:
  - name: self
    type: M2OperationsCoordinatingModule
    description: "Coordinator instance computing execution waves."
  - name: bridge
    type: TwoRCGBridge
    description: "Active RCG bridge holding circuit headers and RCGConnectorRegistry edges."
  - name: target_ref
    type: str
    description: "Root @rcg/... URI whose dependency subgraph is partitioned into waves."
  - name: include_verified
    type: bool
    default: "False"
    kw_only: true
    description: "When True, includes already-verified nodes in returned wave lists for full rebuild audits."
outputs:
  name: wave_plan
  type: Dict[str, Any]
  description: "Wave schedule mapping waves, blame_priority_refs, shielded_refs, open_conflict_refs, and pending_refs."
raises:
  - type: ValueError
    description: "Raised if target_ref is absent from ActiveRCGCircuit or a dependency cycle prevents topological layering."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.update_ops_rcg_state
    name: update_ops_rcg_state
    contract: "Commits the returned wave_plan into @rcg/ops/wave_queue before liaison dispatch."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: "Supplies typed blames_sub_node edges and verified-shield metadata read during wave ordering."
```

Phase B target: `Research/pyramid_graph_model/mind/m2/coordinator.py` (`M2OperationsCoordinatingModule.schedule_bottom_up_waves`).
