---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.save_and_load_connectors
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: save_and_load_connectors
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_3_RCGConnectorRegistry/node_0_5_0_1_3_4_save_and_load_connectors/CORE_0_5_0_1_3_4_save_and_load_connectors.md
super_node:
    name: RCGConnectorRegistry
    path: ../CORE_0_5_0_1_3_RCGConnectorRegistry.md
sub_nodes: []
---

# CORE 0_5_0_1_3_4 — save_and_load_connectors

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.save_and_load_connectors
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [RCGConnectorRegistry](../CORE_0_5_0_1_3_RCGConnectorRegistry.md)

## sub_nodes

*(none — leaf node)*

## definition

Compact shared-wire and `RCG 1` JSON persistence suite (`_to_shared_wire_payload`, `measure_space_efficiency`, `to_dict`, `from_dict`, `save_connectors`, `load_connectors`) guaranteeing deterministic git-friendly serialization (`schema_version='rcg_connectors_v1'`) with zero `O(|E|)` archetype duplication.

## rcg_reads_and_writes

- **Reads:** `self.connectors`, `self.bindings`, and on-disk `RCG 1` JSON at `path: Path`.
- **Writes:** Deterministic sorted JSON file at `path` (creating enclosing directories if absent, or `.rcg_connectors.json` via `TwoRCGBridge.persist_connector_registry()`).

## algorithm_and_branching

1. `_to_shared_wire_payload()`: build sorted `used_connector_ids` & `connector_to_idx`, sorted `node_ids` & `node_to_idx`, and encode bindings via `b.to_compact_row(connector_to_idx, node_to_idx)`.
2. `measure_space_efficiency()`: construct naive per-node embedded edge dicts, serialize both naive and shared wire payloads compactly (`separators=(',', ':'), sort_keys=True`), and return `{naive_embedded_bytes, shared_connector_bytes, bytes_saved, reduction_ratio, num_connectors, num_bindings}`.
3. `to_dict()`: return `{'schema_version': 'rcg_connectors_v1', 'connectors': [...sorted by cid...], 'bindings': [b.to_dict() for b in self.bindings]}`.
4. `from_dict(data)`: construct fresh `RCGConnectorRegistry`, register every `RCGConnector.from_dict(c)`, and re-bind every `ConnectorBinding.from_dict(b)` to rebuild `_binding_key_idx`, `_out_idx`, `_in_idx`.
5. `save_connectors(path)` writes `json.dumps(self.to_dict(), indent=2, sort_keys=True) + '\n'` (UTF-8); `load_connectors(path)` parses JSON and calls `cls.from_dict(data)`.

## edge_cases_and_invariants

- **Empty Registry Efficiency:** When `naive_bytes == 0`, `measure_space_efficiency()` sets `reduction_ratio = 0.0` without `ZeroDivisionError`.
- **Index Rebuild on Load:** `from_dict` routes bindings through `reg.bind(...)` so `_out_idx`, `_in_idx`, and `_binding_key_idx` are always warm immediately after `load_connectors`.

## design

```yaml
inputs:
  - name: "path"
    type: "Path"
outputs:
  - name: "save_connectors"
    type: "Path"
  - name: "load_connectors"
    type: "RCGConnectorRegistry"
  - name: "measure_space_efficiency"
    type: "Dict[str, Any]"
raises:
  - OSError
  - KeyError
  - json.JSONDecodeError
```

```python
def _to_shared_wire_payload(self) -> Dict[str, Any]: ...
def measure_space_efficiency(self) -> Dict[str, Any]: ...
def to_dict(self) -> Dict[str, Any]: ...
@classmethod
def from_dict(cls, data: Dict[str, Any]) -> "RCGConnectorRegistry": ...
def save_connectors(self, path: Path) -> Path: ...
@classmethod
def load_connectors(cls, path: Path) -> "RCGConnectorRegistry": ...
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
