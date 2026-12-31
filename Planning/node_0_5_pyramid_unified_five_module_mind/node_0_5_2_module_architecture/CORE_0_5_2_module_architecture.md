---
id: graph_model.pyramid_unified_five_module_mind.module_architecture
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
node:
    name: module_architecture
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/CORE_0_5_2_module_architecture.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: pyramid
      path: node_0_5_2_0_pyramid/CORE_0_5_2_0_pyramid.md
    - name: core
      path: node_0_5_2_1_core/CORE_0_5_2_1_core.md
    - name: trinity
      path: node_0_5_2_2_trinity/CORE_0_5_2_2_trinity.md
---

# CORE 0_5_2 — module_architecture

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture
- **level:** 2
- **status:** draft
- **designation:** grouping
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- [pyramid](node_0_5_2_0_pyramid/CORE_0_5_2_0_pyramid.md) — Core multi-basis 48-layer lossless KV Pyramid engine and canonical prompt-template source of truth (`Research/pyramid_graph_model/module_arch/pyramid.py`; compat `lossless_trinity_pyramid.py`).
- [core](node_0_5_2_1_core/CORE_0_5_2_1_core.md) — Shared `LosslessCore` module-interface base and `CoreFrontDoorBundle` container (`Research/pyramid_graph_model/module_arch/core.py`; compat `lossless_trinity_pyramid.py`).
- [trinity](node_0_5_2_2_trinity/CORE_0_5_2_2_trinity.md) — The three-part `LosslessTrinity` (`StateCore` / `ContextCore` / `ServiceCore`) execution pattern shared by modules in `FiveModulePyramidMind` to separate mutable working state, dormant RCG context, and multi-basis Pyramid service steps.

## definition

Shared module execution substrate combining `LosslessMultiBasisPyramid` + canonical `V6`/`B3`/`E4b` templates (`[0_5_2_0]`), `LosslessCore` (`[0_5_2_1]`), and the `StateCore`/`ContextCore`/`ServiceCore` `Trinity` pattern (`[0_5_2_2]`).

## design

```yaml
sub_nodes:
  - pyramid
  - core
  - trinity
```
