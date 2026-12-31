---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.ChronologyInertGate.current_tau
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: current_tau
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_5_ChronologyInertGate/node_0_5_1_1_5_0_current_tau/CORE_0_5_1_1_5_0_current_tau.md
super_node:
    name: ChronologyInertGate
    path: ../CORE_0_5_1_1_5_ChronologyInertGate.md
sub_nodes: []
---

# CORE 0_5_1_1_5_0 — current_tau

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.ChronologyInertGate.current_tau
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ChronologyInertGate](../CORE_0_5_1_1_5_ChronologyInertGate.md)

## sub_nodes

*(none yet)*

## definition

Returns the active urgency threshold `self.tau + self.delta` used by `MindLogisticsBus.route_logistics_envelope` to gate direct-contact routing.

## algorithm_steps

1. Return `self.tau + self.delta` as a `float` (`0.5` under default `tau=0.5`, `delta=0.0`).

## design

```yaml
inputs:
  - name: self
    type: ChronologyInertGate
    description: "Chronology gate instance."
outputs:
  name: threshold
  type: float
  description: "Active urgency threshold self.tau + self.delta."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.route_logistics_envelope
    name: route_logistics_envelope
    contract: "Compares fused_urgency >= self.gate.current_tau() for direct-contact hops."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`ChronologyInertGate.current_tau`).
