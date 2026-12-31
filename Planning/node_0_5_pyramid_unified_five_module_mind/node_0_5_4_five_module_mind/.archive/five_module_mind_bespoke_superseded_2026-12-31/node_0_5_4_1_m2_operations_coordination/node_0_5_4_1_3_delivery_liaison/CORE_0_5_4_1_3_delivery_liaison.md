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
      path: node_0_5_4_1_3_0_DeliveryLiaison/CORE_0_5_4_1_3_0_DeliveryLiaison.md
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

- [DeliveryLiaison](node_0_5_4_1_3_0_DeliveryLiaison/CORE_0_5_4_1_3_0_DeliveryLiaison.md) — Dedicated `local_depth=0` `final_delivery_liaison` class (`Research/pyramid_graph_model/mind/m2/delivery_liaison.py`) owning a single `LosslessMultiBasisPyramid(section_size=480, local_depth=0, pyramid_basis="2d", module_identity="operations_coordinating.output_liaison", recurrent_steps=2)` instance.

## definition

`M2` `final_delivery_liaison` module (`local_depth=0`, `Research/pyramid_graph_model/mind/m2/delivery_liaison.py`; compat `lossless_trinity_pyramid.py` `output_liaison`). Dispatches strictly settled `@rcg/...`, unresolved conflict, and `@rcg/ops/*` `RCGReferenceEnvelope` packets validated by `assert_reference_only_envelope` to zero-LLM `M5` Final Delivery (`[0_5_4_4]`) while upholding `E4b`/`V6` canon (zero condensation-directive phrasing).

## liaison_dispatch_contract

1. **Settled-Ref `M5` Handoffs:** Transmits strictly `@rcg/...` settled target refs, open/conflict refs on escalation, and `control_ref` -> `@rcg/ops/*` (`@rcg/ops/escalation` or `@rcg/ops/budget`) to `M5` without inline code or test payloads.
2. **Canon Purity:** All directive text projected through `DeliveryLiaison` is checked via `rcg_ee.assert_lexical_purity` and avoids banned condensation phrasing completely.

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery
    name: m5_final_delivery
    contract: "Zero-LLM final delivery compiler dereferencing settled/open @rcg/... refs from M2."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Validates every M2 -> M5 RCGReferenceEnvelope prior to delivery assembly."
sub_nodes:
  - DeliveryLiaison
```

Phase B target: `Research/pyramid_graph_model/mind/m2/delivery_liaison.py`.
