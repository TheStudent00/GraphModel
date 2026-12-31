---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: service_core
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_2_service_core/CORE_0_5_2_2_2_service_core.md
super_node:
    name: trinity
    path: ../CORE_0_5_2_2_trinity.md
sub_nodes:
    - name: ServiceCore
      designation: code (class)
      has_core: false
    - name: LosslessTrinity
      designation: code (class)
      has_core: false
    - name: execute_service_step
      designation: code (method)
      has_core: false
---

# CORE 0_5_2_2_2 — service_core

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [trinity](../CORE_0_5_2_2_trinity.md)

## sub_nodes

- ServiceCore — code (class) *(has_core: false)*
- LosslessTrinity — code (class) *(has_core: false)*
- execute_service_step — code (method) *(has_core: false)*

## definition

The `Service` core and composite `LosslessTrinity` execution wrapper (`Research/pyramid_graph_model/module_arch/trinity/service_core.py`). Couples `StateCore` (`[0_5_2_2_0]`), `ContextCore` (`[0_5_2_2_1]`), `LosslessCore` (`[0_5_2_1]`), and `LosslessMultiBasisPyramid` (`[0_5_2_0]`) to execute multi-basis `UP -> DOWN` and `3D` Pyramid passes and commit outputs into the Active `RCG`.

## service_core_contract

1. **Unified `Trinity` Execution Cycle:** `LosslessTrinity` activates focal context via `ContextCore`, invokes `LosslessMultiBasisPyramid` (`[0_5_2_0]`) via `ServiceCore.execute_service_step` under canonical `V6`/`B3`/`E4b` prompts, updates `StateCore`, and writes resulting RCG nodes/edges before returning `@rcg/...` references.
2. **Zero-LLM Compatibility:** Modules marked zero-LLM (`M4`, `M5`, `certainty`, `belief_revision`) never invoke neural `ServiceCore` generation.

## design

```yaml
inline:
  ServiceCore:
    designation: code (class)
    description: "Executes multi-basis UP -> DOWN / 3D Pyramid digestion steps over ContextCore handles and writes results to StateCore."
  LosslessTrinity:
    designation: code (class)
    description: "Unified StateCore + ContextCore + ServiceCore module wrapper executing canonical V6/B3/E4b Pyramid passes."
  execute_service_step:
    designation: code (method)
    description: "Runs one Pyramid service pass using canonical V6/B3 templates and registers resulting artifacts into the Active RCG."
```

Phase B target: `Research/pyramid_graph_model/module_arch/trinity/service_core.py`.
