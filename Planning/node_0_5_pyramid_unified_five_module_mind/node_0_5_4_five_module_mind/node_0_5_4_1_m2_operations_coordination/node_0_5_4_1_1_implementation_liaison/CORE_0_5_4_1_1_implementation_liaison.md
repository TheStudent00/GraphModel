---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: implementation_liaison
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_1_implementation_liaison/CORE_0_5_4_1_1_implementation_liaison.md
super_node:
    name: m2_operations_coordination
    path: ../CORE_0_5_4_1_m2_operations_coordination.md
sub_nodes:
    - name: ImplementationLiaison
      designation: code (class)
      has_core: false
    - name: dispatch_m3_reference_envelope
      designation: code (method)
      has_core: false
---

# CORE 0_5_4_1_1 — implementation_liaison

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m2_operations_coordination](../CORE_0_5_4_1_m2_operations_coordination.md)

## sub_nodes

- ImplementationLiaison — code (class) *(has_core: false)*
- dispatch_m3_reference_envelope — code (method) *(has_core: false)*

## definition

`M2` `code_implementation_liaison` (`local_depth=0`, `Research/pyramid_graph_model/mind/m2/implementation_liaison.py`). Executes single-step selective `Global-Up` / `Global-Down` subgraph handoffs between `M2` (`[0_5_4_1_0]`) and `M3A`/`M3B`/`M3C` (`[0_5_4_2]`), transmitting strictly `RCGReferenceEnvelope` packets validated by `assert_reference_only_envelope`.

## liaison_dispatch_contract

1. **Reference-Only `M3` Handoffs:** Every packet sent to `M3A`, `M3B`, or `M3C` carries strictly `target_ref`, `ref_ids` (spec, data, prior, conflict, and blame `@rcg/...` refs), and `control_ref` -> `@rcg/ops/...` — zero raw dicts, prose, code strings, or tracebacks.

## design

```yaml
inline:
  ImplementationLiaison:
    designation: code (class)
    description: "Dedicated local_depth=0 liaison routing M2 <-> M3A/M3B/M3C subgraph handoffs via strictly reference-only envelopes."
  dispatch_m3_reference_envelope:
    designation: code (method)
    description: "Dispatches a validated RCGReferenceEnvelope (target_ref, ref_ids, control_ref -> @rcg/ops/...) to M3A, M3B, or M3C."
```

Phase B target: `Research/pyramid_graph_model/mind/m2/implementation_liaison.py`.
