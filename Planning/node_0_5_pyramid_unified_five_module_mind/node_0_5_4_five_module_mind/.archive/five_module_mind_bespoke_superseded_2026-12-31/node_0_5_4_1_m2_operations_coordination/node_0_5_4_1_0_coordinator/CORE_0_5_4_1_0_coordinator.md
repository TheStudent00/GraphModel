---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: coordinator
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_0_coordinator/CORE_0_5_4_1_0_coordinator.md
super_node:
    name: m2_operations_coordination
    path: ../CORE_0_5_4_1_m2_operations_coordination.md
sub_nodes:
    - name: M2OperationsCoordinatingModule
      path: node_0_5_4_1_0_0_M2OperationsCoordinatingModule/CORE_0_5_4_1_0_0_M2OperationsCoordinatingModule.md
---

# CORE 0_5_4_1_0 — coordinator

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m2_operations_coordination](../CORE_0_5_4_1_m2_operations_coordination.md)

## sub_nodes

- [M2OperationsCoordinatingModule](node_0_5_4_1_0_0_M2OperationsCoordinatingModule/CORE_0_5_4_1_0_0_M2OperationsCoordinatingModule.md) — Stateful `M2` coordinator class (`Research/pyramid_graph_model/lossless_trinity_pyramid.py:1717`) owning `ChronologyInertGate(name="m2_eta_chronology", min_runs=8)`, the hidden `_hidden_budget_ledger` (`eta_build`, `eta_debug`, `buffer`, `gate_g`, `turns_elapsed`, `overrun_escalated`), and the three `local_depth=0` `LosslessMultiBasisPyramid` liaison pyramids (`implementation_liaison`, `laboratory_liaison`, `delivery_liaison`; compat aliases `coder_liaison`, `lab_liaison`, `output_liaison`).

## definition

`M2` Operations Coordinator module (`Research/pyramid_graph_model/mind/m2/coordinator.py`; compat `lossless_trinity_pyramid.py`). Dereferences inbound `@rcg/...` references via `TwoRCGBridge.dereference_rcg_refs` (`O(1)`), inspects live `ActiveRCGCircuit` status (open nodes, 7-axis certainty levels, open `CONFLICT_FLAGGED_M3B_VS_M3C` disputes, `blames_sub_node` edges), commits `ChronologyInertGate` ($g=0.0$, `min_chronology_runs=8`), hidden `ETA` budget snapshots, and wave queues into `@rcg/ops/*` nodes prior to any liaison dispatch, and drives the three `local_depth=0` liaisons.

## m2_coordinator_contract

1. **Active `RCG` Read/Write & `@rcg/ops/*` Write-Before-Send:** Dereferences incoming `RCGReferenceEnvelope` packets in `O(1)`, reads live `[0_5_0]` Hub topology, and writes `ChronologyInertGate` ($g = 0.0$), hidden `ETA` budgets, and wave schedules into `@rcg/ops/*` nodes before waking any liaison (zero `ETA` fields or `@rcg/ops/eta*` URIs ever reach `M3`).
2. **Blame-First Bottom-Up Wave Scheduling:** Orders leaf `sub_node`s ahead of callers along `depends_on` edges (`[0_5_0_1]`), prioritizing `blames_sub_node` culprit `sub_node`s (`[0_5_3_2]`) while honoring verified shields (`certainty_u >= 0.99` or passing status without traced error frames).

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Supplies live depends_on, blames_sub_node, and CONFLICT_FLAGGED_M3B_VS_M3C graph topology."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.dereference_envelope_bundle
    name: dereference_envelope_bundle
    contract: "Provides O(1) read views over incoming M1/M3/M4 RCGReferenceEnvelope packets."
sub_nodes:
  - M2OperationsCoordinatingModule
```

Phase B target: `Research/pyramid_graph_model/mind/m2/coordinator.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
