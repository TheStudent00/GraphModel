---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.project_to_active_circuit
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: project_to_active_circuit
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_2_active_circuit/node_0_5_0_2_1_project_to_active_circuit/CORE_0_5_0_2_1_project_to_active_circuit.md
super_node:
    name: active_circuit
    path: ../CORE_0_5_0_2_active_circuit.md
sub_nodes: []
---

# CORE 0_5_0_2_1 — project_to_active_circuit

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.project_to_active_circuit
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [active_circuit](../CORE_0_5_0_2_active_circuit.md)

## sub_nodes

*(none — leaf node)*

## definition

Bidirectional synchronization bridge between `RCGConnectorRegistry` compact bindings (`[0_5_0_1]`) and live `ActiveRCGCircuit` edges (`project_to_active_circuit` and `import_from_active_circuit`, invoked via `TwoRCGBridge.project_connectors_to_circuit`), guaranteeing zero dropped or duplicated edges.

## rcg_reads_and_writes

- **Reads:** `RCGConnectorRegistry.bindings` and `get_connector(b.connector_id)` on forward projection; `circuit.edges` (`src_id`, `dst_id`, `edge_type`, `weight`, `metadata`) on reverse import.
- **Writes:** Registers missing endpoints in `circuit.headers` (`sub_node` for `src_node_id`, `node` for `dst_node_id`), appends/deduplicates `EdgeRecord`s in `circuit.edges`, and upserts `ConnectorBinding`s back into `RCGConnectorRegistry`.

## algorithm_and_branching

1. **Forward (`project_to_active_circuit(self, circuit)`):** Resolve `connect_fn = getattr(circuit, 'connect', None) or circuit.add_edge`. For each `b in self.bindings`: fetch `conn = self.get_connector(b.connector_id)`. Auto-register missing `b.src_node_id` (`designation='sub_node'`) and `b.dst_node_id` (`designation='node'`). Call `connect_fn` with `(b.src_node_id, b.dst_node_id, conn.circuit_edge_type, weight=b.pyramid_weight, metadata={'connector_id': conn.connector_id, 'archetype_slug': conn.archetype_slug, 'commit_epoch': b.commit_epoch, 'instance_payload_ref': b.instance_payload_ref})` and increment `projected`.
2. **Reverse (`import_from_active_circuit(self, circuit, *, commit_epoch='')`):** Map fallback `edge_type` via `{'calls': 'defines_to_uses_var', 'sub_node_of': 'sub_node_of', 'co_node_of': 'produces_input_for_conode', 'verifies': 'verifies_contract', 'falsifies': 'falsifies_candidate'}`. For each `e in circuit.edges`, prefer `meta.get('connector_id')` if registered in `self.connectors`, else fallback, and call `self.bind(...)`.

## edge_cases_and_invariants

- **Zero Duplicate Edges on Repeated Sync:** `ActiveRCGCircuit.add_edge` deduplicates by `(src_id, dst_id, edge_type)` and `RCGConnectorRegistry.bind` deduplicates by `(connector_id, src_node_id, dst_node_id)`, so round-tripping `project_to_active_circuit` -> `import_from_active_circuit` drops 0 and duplicates 0 edges.
- **Auto-Registration:** Unregistered endpoints in `ActiveRCGCircuit` are registered automatically before `add_edge` so `KeyError` never occurs during projection.

## design

```yaml
inputs:
  - name: "self"
    type: "RCGConnectorRegistry"
  - name: "circuit"
    type: "ActiveRCGCircuit"
  - name: "commit_epoch"
    type: "str"
    default: ""
outputs:
  - name: "project_to_active_circuit"
    type: "int"
  - name: "import_from_active_circuit"
    type: "int"
raises:
  - KeyError
```

```python
def project_to_active_circuit(self, circuit: ActiveRCGCircuit) -> int: ...
def import_from_active_circuit(
    self,
    circuit: ActiveRCGCircuit,
    *,
    commit_epoch: str = "",
) -> int:
```

Phase B target: `Research/pyramid_graph_model/rcg/active_circuit.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
