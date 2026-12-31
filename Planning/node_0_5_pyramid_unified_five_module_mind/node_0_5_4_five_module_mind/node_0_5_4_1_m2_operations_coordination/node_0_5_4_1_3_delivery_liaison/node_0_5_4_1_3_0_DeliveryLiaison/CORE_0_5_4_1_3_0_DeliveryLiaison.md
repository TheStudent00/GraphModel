---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.delivery_liaison.DeliveryLiaison
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: DeliveryLiaison
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_3_delivery_liaison/node_0_5_4_1_3_0_DeliveryLiaison/CORE_0_5_4_1_3_0_DeliveryLiaison.md
super_node:
    name: delivery_liaison
    path: ../CORE_0_5_4_1_3_delivery_liaison.md
sub_nodes:
    - name: dispatch_m5_reference_envelope
      path: node_0_5_4_1_3_0_0_dispatch_m5_reference_envelope/CORE_0_5_4_1_3_0_0_dispatch_m5_reference_envelope.md
---

# CORE 0_5_4_1_3_0 — DeliveryLiaison

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.delivery_liaison.DeliveryLiaison
- **level:** 5
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [delivery_liaison](../CORE_0_5_4_1_3_delivery_liaison.md)

## sub_nodes

- [dispatch_m5_reference_envelope](node_0_5_4_1_3_0_0_dispatch_m5_reference_envelope/CORE_0_5_4_1_3_0_0_dispatch_m5_reference_envelope.md) — Constructs, validates, and dispatches settled `@rcg/...` target, conflict, and `@rcg/ops/*` refs to zero-LLM `M5`.

## definition

Dedicated `local_depth=0` `final_delivery_liaison` class (`Research/pyramid_graph_model/mind/m2/delivery_liaison.py`) owning a single `LosslessMultiBasisPyramid(section_size=480, local_depth=0, pyramid_basis="2d", module_identity="operations_coordinating.output_liaison", recurrent_steps=2)` instance. Hands settled or overrun-escalated `@rcg/...` subgraph pointers from `M2` to strictly zero-LLM `M5` (`[0_5_4_4]`) for deterministic artifact assembly and `MindsEye` telemetry emission.

## liaison_architecture

1. **Terminal-Only Activation:** Remains dormant during normal bottom-up build/verify waves and wakes solely on root `Rung 0` settlement or `M2.check_and_escalate_if_overrun`.
2. **Zero Condensation Directive:** Uses exact verbatim-anchor directives for `LosslessMultiBasisPyramid` projection, avoiding any banned condensation verbs (`assert_lexical_purity` enforced).

## design

```yaml
bases: []
inputs:
  - name: local_depth
    type: int
    default: "0"
    description: "Enforced 0 for single-step Global-Up/Down liaison routing to M5."
  - name: pyramid_basis
    type: str
    default: "'2d'"
    description: "Projection basis for the underlying LosslessMultiBasisPyramid."
  - name: recurrent_steps
    type: int
    default: "2"
    description: "Recurrent steps applied during final delivery anchor projection."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery
    name: m5_final_delivery
    contract: "Zero-LLM final delivery module dereferencing settled and @rcg/ops/* handles to write deliverable artifacts."
sub_nodes:
  - dispatch_m5_reference_envelope
```

Phase B target: `Research/pyramid_graph_model/mind/m2/delivery_liaison.py` (`DeliveryLiaison`).
