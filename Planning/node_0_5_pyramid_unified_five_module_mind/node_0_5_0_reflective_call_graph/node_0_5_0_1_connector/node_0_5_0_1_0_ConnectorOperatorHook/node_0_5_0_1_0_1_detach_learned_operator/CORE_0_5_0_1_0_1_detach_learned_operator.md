---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.detach_learned_operator
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: detach_learned_operator
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_0_ConnectorOperatorHook/node_0_5_0_1_0_1_detach_learned_operator/CORE_0_5_0_1_0_1_detach_learned_operator.md
super_node:
    name: ConnectorOperatorHook
    path: ../CORE_0_5_0_1_0_ConnectorOperatorHook.md
sub_nodes: []
---

# CORE 0_5_0_1_0_1 — detach_learned_operator

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.detach_learned_operator
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ConnectorOperatorHook](../CORE_0_5_0_1_0_ConnectorOperatorHook.md)

## sub_nodes

*(none — leaf node)*

## definition

Detaches any runtime learned callable (`_custom_fn = None`) from the shared `ConnectorOperatorHook` while preserving serializable provenance metadata (`weight_ref`, `rank`) and restoring zero-parameter `scalar_gain` transport.

## rcg_reads_and_writes

- **Reads:** `self.mode`, `self._custom_fn`.
- **Writes:** Sets `self._custom_fn = None`; if `self.mode == 'learned_operator'`, resets `self.mode = 'scalar_gain'`. Preserves `self.weight_ref` and `self.rank`.

## algorithm_and_branching

1. Clear `self._custom_fn = None`.
2. Branch: if `self.mode == 'learned_operator'`, set `self.mode = 'scalar_gain'` so subsequent `forward_latent` calls execute deterministic scalar-gain scaling.

## edge_cases_and_invariants

- Idempotent when called on an already-detached hook (`_custom_fn` already `None`).
- Preserves `weight_ref` and `rank` so audit logs and `RCG 1` checkpoints retain which operator weight reference was last bound before detachment.

## design

```yaml
inputs: []
outputs:
  - name: "return"
    type: "None"
```

```python
def detach_learned_operator(self) -> None:
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
