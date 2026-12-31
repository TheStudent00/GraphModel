---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.core
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: core
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_1_core/CORE_0_5_2_1_core.md
super_node:
    name: module_architecture
    path: ../CORE_0_5_2_module_architecture.md
sub_nodes:
    - name: LosslessCore
      designation: code (class)
      has_core: false
    - name: attach_front_door_and_gains
      designation: code (method)
      has_core: false
---

# CORE 0_5_2_1 — core

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.core
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [module_architecture](../CORE_0_5_2_module_architecture.md)

## sub_nodes

- LosslessCore — code (class) *(has_core: false)*
- attach_front_door_and_gains — code (method) *(has_core: false)*

## definition

Shared `LosslessCore` module-interface base (`Research/pyramid_graph_model/module_arch/core.py`; compat `lossless_trinity_pyramid.py`). Standardizes how every module in `FiveModulePyramidMind` dereferences incoming `RCGReferenceEnvelope` packets (`[0_5_1_1]`), attaches `<1 ms` front-door context (`[0_5_0_0]`), applies `[0_5_0_3]` 7-axis certainty `4D` `attention_gain_v1` weights, and executes Write-Before-Send back into `[0_5_0]`.

## core_interface_contract

1. **Uniform Hub Attachment:** Every `LosslessCore` binds a `TwoRCGBridge` (`[0_5_0_0]`), `ActiveRCGCircuit` (`[0_5_0_2]`), and `assert_reference_only_envelope` validator (`[0_5_1_1]`).
2. **Front-Door + Certainty Gain Pipeline:** `attach_front_door_and_gains` resolves `@rcg/...` refs in `O(1)`, merges canonical `E4b` prior notes idempotently, and computes `4D` `attention_gain_v1` masks before any `LosslessMultiBasisPyramid` forward call.

## co_node_boundaries

- **Upstream Premises:** `node` (`[0_5_0_0]`), `certainty` (`[0_5_0_3]`), `dereference_and_validation` (`[0_5_1_1]`), and `pyramid` (`[0_5_2_0]`).
- **Co-Nodes:** Composed into `StateCore`, `ContextCore`, and `ServiceCore` inside `trinity` (`[0_5_2_2]`).
- **Downstream Dependents:** Used uniformly by `M1`..`M5` (`[0_5_4]`).

## design

```yaml
inline:
  LosslessCore:
    designation: code (class)
    description: "Standardized module core binding RCGReferenceEnvelope dereferencing, front-door scanning, certainty gains, and Write-Before-Send."
  attach_front_door_and_gains:
    designation: code (method)
    description: "Attaches <1 ms front-door prior notes and 4D attention_gain_v1 KV weights from dereferenced @rcg/... Hub handles."
```

Phase B target: `Research/pyramid_graph_model/module_arch/core.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
