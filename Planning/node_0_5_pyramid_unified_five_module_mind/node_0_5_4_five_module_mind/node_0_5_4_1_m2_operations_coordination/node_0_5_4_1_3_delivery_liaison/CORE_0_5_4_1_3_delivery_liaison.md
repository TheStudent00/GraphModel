---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.delivery_liaison
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: delivery_liaison
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_3_delivery_liaison/CORE_0_5_4_1_3_delivery_liaison.md
super_node:
    name: m2_operations_coordination
    path: ../CORE_0_5_4_1_m2_operations_coordination.md
sub_nodes:
    - name: DeliveryLiaison
      designation: code (class)
      has_core: false
    - name: dispatch_m5_reference_envelope
      designation: code (method)
      has_core: false
---

# CORE 0_5_4_1_3 — delivery_liaison

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.delivery_liaison
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m2_operations_coordination](../CORE_0_5_4_1_m2_operations_coordination.md)

## sub_nodes

- DeliveryLiaison — code (class) *(has_core: false)*
- dispatch_m5_reference_envelope — code (method) *(has_core: false)*

## definition

`M2` `final_delivery_liaison` (`local_depth=0`, `Research/pyramid_graph_model/mind/m2/delivery_liaison.py`). Dispatches strictly settled `@rcg/...` `RCGReferenceEnvelope` packets validated by `assert_reference_only_envelope` to zero-LLM `M5` Final Delivery (`[0_5_4_4]`) with zero `"summary"` phrasing in delivery directives.

## liaison_dispatch_contract

1. **Settled-Ref `M5` Handoffs & Canon Compliance:** Dispatches strictly settled `@rcg/...` target and artifact refs (`control_ref` -> `@rcg/ops/...`) to `M5` without raw inline code/test blobs and without leaking `"summary"` wording.

## design

```yaml
inline:
  DeliveryLiaison:
    designation: code (class)
    description: "Dedicated local_depth=0 liaison routing settled RCG node references from M2 to zero-LLM M5 Final Delivery."
  dispatch_m5_reference_envelope:
    designation: code (method)
    description: "Dispatches strictly settled @rcg/... RCGReferenceEnvelope packets to M5 with zero summary phrasing."
```

Phase B target: `Research/pyramid_graph_model/mind/m2/delivery_liaison.py`.
