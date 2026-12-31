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
      designation: code (class)
      has_core: false
    - name: schedule_bottom_up_waves
      designation: code (method)
      has_core: false
    - name: update_ops_rcg_state
      designation: code (method)
      has_core: false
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

- M2OperationsCoordinatingModule — code (class) *(has_core: false)*
- schedule_bottom_up_waves — code (method) *(has_core: false)*
- update_ops_rcg_state — code (method) *(has_core: false)*

## definition

`M2` Operations Coordinator core (`Research/pyramid_graph_model/mind/m2/coordinator.py`; compat `lossless_trinity_pyramid.py`). Dereferences incoming `@rcg/...` refs via `TwoRCGBridge.dereference_rcg_refs`, reads live `ActiveRCGCircuit` state (open nodes, certainty levels, unresolved `M3B-vs-M3C` conflicts, `blames_sub_node` edges), writes scheduling, wave, and `ChronologyInertGate` ($g = 0.0$) budget state into `@rcg/ops/*` nodes, and drives the three `local_depth=0` liaisons.

## m2_coordinator_contract

1. **Active `RCG` Read/Write & `@rcg/ops/*` Write-Before-Send:** Dereferences incoming `@rcg/...` packets in `O(1)`, reads live `[0_5_0]` Hub state, and commits `ChronologyInertGate` ($g = 0.0$), wave queues, and budget telemetry into `@rcg/ops/*` nodes + typed connectors prior to any liaison dispatch.
2. **Blame-First Bottom-Up Wave Scheduling:** Orders leaf `sub_node`s before integrating `super_node`s along `depends_on` edges (`[0_5_0_1]`), routing `blames_sub_node` edges (`[0_5_3_2]`) straight back to culprit `sub_node`s before re-testing callers.

## design

```yaml
inline:
  M2OperationsCoordinatingModule:
    designation: code (class)
    description: "Trinity-backed M2 Operations Coordinator reading live RCG state, writing @rcg/ops/* control state, and scheduling bottom-up waves."
  schedule_bottom_up_waves:
    designation: code (method)
    description: "Computes dependency-ordered bottom-up execution waves and prioritizes blamed sub_nodes on empirical failure."
  update_ops_rcg_state:
    designation: code (method)
    description: "Writes ChronologyInertGate (g=0.0), wave/queue status, and budget tracking into @rcg/ops/* nodes before liaison dispatch."
```

Phase B target: `Research/pyramid_graph_model/mind/m2/coordinator.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
