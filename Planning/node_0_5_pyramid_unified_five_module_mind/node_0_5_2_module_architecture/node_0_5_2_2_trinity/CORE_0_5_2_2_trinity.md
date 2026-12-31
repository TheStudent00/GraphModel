---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
node:
    name: trinity
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/CORE_0_5_2_2_trinity.md
super_node:
    name: module_architecture
    path: ../CORE_0_5_2_module_architecture.md
sub_nodes:
    - name: state_core
      path: node_0_5_2_2_0_state_core/CORE_0_5_2_2_0_state_core.md
    - name: context_core
      path: node_0_5_2_2_1_context_core/CORE_0_5_2_2_1_context_core.md
    - name: service_core
      path: node_0_5_2_2_2_service_core/CORE_0_5_2_2_2_service_core.md
---

# CORE 0_5_2_2 — trinity

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity
- **level:** 3
- **status:** draft
- **designation:** grouping
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [module_architecture](../CORE_0_5_2_module_architecture.md)

## sub_nodes

- [state_core](node_0_5_2_2_0_state_core/CORE_0_5_2_2_0_state_core.md) — The `State` core of the `LosslessTrinity` architecture (`Research/pyramid_graph_model/module_arch/trinity/state_core.py`; compat `lossless_trinity_pyramid.py`).
- [context_core](node_0_5_2_2_1_context_core/CORE_0_5_2_2_1_context_core.md) — The `Context` core of the `LosslessTrinity` architecture (`Research/pyramid_graph_model/module_arch/trinity/context_core.py`; compat `lossless_trinity_pyramid.py`).
- [service_core](node_0_5_2_2_2_service_core/CORE_0_5_2_2_2_service_core.md) — The `Service` core and composite `LosslessTrinity` execution wrapper (`Research/pyramid_graph_model/module_arch/trinity/service_core.py`; compat `lossless_trinity_pyramid.py`).

## definition

The three-part `LosslessTrinity` (`StateCore` / `ContextCore` / `ServiceCore`) execution pattern shared by modules in `FiveModulePyramidMind` to separate mutable working state, dormant RCG context, and multi-basis Pyramid service steps.

## design

```yaml
sub_nodes:
  - state_core
  - context_core
  - service_core
```
