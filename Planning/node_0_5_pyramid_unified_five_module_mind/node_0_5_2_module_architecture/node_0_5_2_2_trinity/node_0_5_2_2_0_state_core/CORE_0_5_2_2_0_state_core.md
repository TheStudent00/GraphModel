---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: state_core
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_0_state_core/CORE_0_5_2_2_0_state_core.md
super_node:
    name: trinity
    path: ../CORE_0_5_2_2_trinity.md
sub_nodes:
    - name: StateCore
      designation: code (class)
      has_core: false
    - name: update_working_state
      designation: code (method)
      has_core: false
---

# CORE 0_5_2_2_0 — state_core

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [trinity](../CORE_0_5_2_2_trinity.md)

## sub_nodes

- StateCore — code (class) *(has_core: false)*
- update_working_state — code (method) *(has_core: false)*

## definition

The `State` core of the `LosslessTrinity` architecture (`Research/pyramid_graph_model/module_arch/trinity/state_core.py`). Tracks active `Reflective Call Graph` concepts, matched nodes, open work items, and `@rcg/ops/*` scheduling/budget state cleanly separated from dormant context and neural Pyramid execution.

## state_core_contract

1. **Explicit Working State Separation:** Stores strictly structured active-node IDs, open items, and budget counters (`@rcg/ops/*`) rather than mixing raw prompt text into state objects.
2. **Write-Before-Send Persistence:** `update_working_state` writes state transitions into `ActiveRCGCircuit` (`[0_5_0_2]`) before any outbound `RCGReferenceEnvelope` is emitted.

## design

```yaml
inline:
  StateCore:
    designation: code (class)
    description: "Holds mutable module working state, active RCG node IDs, open items, and wave/budget counters backed by @rcg/... refs."
  update_working_state:
    designation: code (method)
    description: "Updates tracked RCG concepts, matched nodes, and open items and persists state deltas via Write-Before-Send."
```

Phase B target: `Research/pyramid_graph_model/module_arch/trinity/state_core.py`.
