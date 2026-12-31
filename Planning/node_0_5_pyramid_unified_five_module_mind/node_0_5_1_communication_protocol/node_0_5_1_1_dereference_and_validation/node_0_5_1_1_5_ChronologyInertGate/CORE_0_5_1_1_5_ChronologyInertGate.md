---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.ChronologyInertGate
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: ChronologyInertGate
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_5_ChronologyInertGate/CORE_0_5_1_1_5_ChronologyInertGate.md
super_node:
    name: dereference_and_validation
    path: ../CORE_0_5_1_1_dereference_and_validation.md
sub_nodes:
    - name: current_tau
      path: node_0_5_1_1_5_0_current_tau/CORE_0_5_1_1_5_0_current_tau.md
---

# CORE 0_5_1_1_5 — ChronologyInertGate

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.ChronologyInertGate
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [dereference_and_validation](../CORE_0_5_1_1_dereference_and_validation.md)

## sub_nodes

- [current_tau](node_0_5_1_1_5_0_current_tau/CORE_0_5_1_1_5_0_current_tau.md) — Returns the active urgency threshold `self.tau + self.delta` used by `MindLogisticsBus.route_logistics_envelope` to gate direct-contact routing.

## definition

Inert Horizon-3 urgency threshold gate (`tau=0.5`, `delta=0.0` until chronology activates / `min_chronology_runs` is met) used by `MindLogisticsBus` to gate direct-contact hops vs. `M2` fallback reroutes.

## attributes_and_invariants

- `tau: float = 0.5` — baseline urgency threshold stored as `float(tau)`.
- `delta: float = 0.0` — chronology adjustment offset stored as `float(delta)`; remains `0.0` until chronology activates.
- `current_tau()` returns `self.tau + self.delta` (`0.5` by default).

## design

```yaml
inputs:
  - name: tau
    type: float
    default: "0.5"
    kw_only: true
    description: "Base direct-contact urgency threshold."
  - name: delta
    type: float
    default: "0.0"
    kw_only: true
    description: "Inert Horizon-3 chronology offset (0.0 until chronology activates)."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus
    name: MindLogisticsBus
    contract: "Compares fused_urgency = float(urgency_llm) against gate.current_tau() during route_logistics_envelope."
sub_nodes:
  - current_tau
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`ChronologyInertGate`).
