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
    - name: CoreFrontDoorBundle
      path: node_0_5_2_1_0_CoreFrontDoorBundle/CORE_0_5_2_1_0_CoreFrontDoorBundle.md
    - name: LosslessCore
      path: node_0_5_2_1_1_LosslessCore/CORE_0_5_2_1_1_LosslessCore.md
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

- [CoreFrontDoorBundle](node_0_5_2_1_0_CoreFrontDoorBundle/CORE_0_5_2_1_0_CoreFrontDoorBundle.md) — Structured dataclass returned by `LosslessCore.attach_front_door_and_gains`, bundling dereferenced `@rcg/...` records, merged canonical `E4b` prior notes, deduplicated `RCG 2` `latent_ids`, per-slot 7-axis certainty reports, and `4D` `attention_gain_v1` weights.
- [LosslessCore](node_0_5_2_1_1_LosslessCore/CORE_0_5_2_1_1_LosslessCore.md) — Standardized single-Core base class binding a `LosslessMultiBasisPyramid` to `TwoRCGBridge`, `ActiveRCGCircuit`, `RCGReferenceEnvelope` validation, front-door certainty gain attachment, and Write-Before-Send persistence.

## definition

Shared `LosslessCore` module-interface base and `CoreFrontDoorBundle` container (`Research/pyramid_graph_model/module_arch/core.py`; compat `lossless_trinity_pyramid.py`). Standardizes how every module in `FiveModulePyramidMind` validates and dereferences incoming `RCGReferenceEnvelope` packets (`[0_5_1_1]`), attaches `<1 ms` front-door context (`[0_5_0_0]`), applies `[0_5_0_3]` 7-axis certainty `4D` `attention_gain_v1` weights, and commits Write-Before-Send outputs back into `[0_5_0]`.

## core_interface_contract

1. **Uniform Hub Attachment:** Every `LosslessCore` binds a `LosslessMultiBasisPyramid` (`[0_5_2_0_6]`), `TwoRCGBridge` (`[0_5_0_0]`), `ActiveRCGCircuit` (`[0_5_0_2]`), and `assert_reference_only_envelope` validator (`[0_5_1_1]`).
2. **Front-Door + Certainty Gain Pipeline:** `attach_front_door_and_gains` resolves `@rcg/...` refs in `O(1)`, merges canonical `E4b` prior notes idempotently, and computes `4D` `attention_gain_v1` masks before any `LosslessMultiBasisPyramid.forward` call.
3. **Write-Before-Send Outbound Discipline:** `commit_and_emit_refs` persists all produced nodes, live KV handles, and typed `RCGConnector` edges into `[0_5_0]` before returning a validated `RCGReferenceEnvelope`.

## co_node_boundaries

- **Upstream Premises:** `node` (`[0_5_0_0]`), `active_circuit` (`[0_5_0_2]`), `certainty` (`[0_5_0_3]`), `communication_protocol` (`[0_5_1]`), and `pyramid` (`[0_5_2_0]`).
- **Co-Nodes:** Subclassed by `StateCore`, `ContextCore`, and `ServiceCore` inside `trinity` (`[0_5_2_2]`).
- **Downstream Dependents:** Used uniformly across `M1`..`M5` (`[0_5_4]`).

## design

```yaml
sub_nodes:
- CoreFrontDoorBundle
- LosslessCore
co_nodes:
- id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation
  name: dereference_and_validation
  contract: Validates strict RCGReferenceEnvelope payloads before dereferencing.
- id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
  name: certainty
  contract: Computes 7-axis certainty and maps smooth confidence scores into 4D attention_gain_v1.
```

Phase B target: `Research/pyramid_graph_model/module_arch/core.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
