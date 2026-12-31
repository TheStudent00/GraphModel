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
      path: node_0_5_2_2_0_0_StateCore/CORE_0_5_2_2_0_0_StateCore.md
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

- [StateCore](node_0_5_2_2_0_0_StateCore/CORE_0_5_2_2_0_0_StateCore.md) — Mutable working-state subclass of `LosslessCore` (`local_depth=0`, `pyramid_basis='2d'`) maintaining structured active `@rcg/...` node IDs, open items, conflict refs, and budget counters backed by `@rcg/ops/<module_name>/state`.

## definition

The `State` core of the `LosslessTrinity` architecture (`Research/pyramid_graph_model/module_arch/trinity/state_core.py`; compat `lossless_trinity_pyramid.py`). Tracks active `Reflective Call Graph` concepts, matched nodes, open work items, and `@rcg/ops/*` scheduling/budget state cleanly separated from dormant context and neural Pyramid execution.

## state_core_contract

1. **Explicit Working State Separation:** Stores strictly structured active-node IDs, open items, and budget counters (`@rcg/ops/*`) rather than mixing raw prompt text into state objects.
2. **Zero-Local-Depth State Digestion:** Configures its underlying `LosslessMultiBasisPyramid` with `local_depth=0`, `pyramid_basis="2d"`, and `section_size=max(320, section_size)` so state encoding stays compact and fast.
3. **Write-Before-Send Persistence:** `StateCore.update_working_state` writes state transitions into `@rcg/ops/*` and `ActiveRCGCircuit` (`[0_5_0_2]`) before any outbound `RCGReferenceEnvelope` is emitted.

## co_node_boundaries

- **Upstream Premises:** Inherits `LosslessCore` (`[0_5_2_1_1]`) and writes `@rcg/ops/*` state into `[0_5_0_0]` / `[0_5_0_2]`.
- **Co-Nodes:** Paired with `ContextCore` (`[0_5_2_2_1]`) and `ServiceCore` (`[0_5_2_2_2]`) inside `LosslessTrinity`.
- **Downstream Dependents:** Conditions `ServiceCore` execution and exposes `@rcg/ops/*` `control_ref` handles for `RCGReferenceEnvelope`.

## design

```yaml
sub_nodes:
- StateCore
co_nodes:
- id: graph_model.pyramid_unified_five_module_mind.module_architecture.core.LosslessCore
  name: LosslessCore
  contract: Base class providing front-door attachment, certainty gains, and commit_and_emit_refs.
```

Phase B target: `Research/pyramid_graph_model/module_arch/trinity/state_core.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
