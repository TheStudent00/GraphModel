---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.bind
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: bind
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_3_RCGConnectorRegistry/node_0_5_0_1_3_1_bind/CORE_0_5_0_1_3_1_bind.md
super_node:
    name: RCGConnectorRegistry
    path: ../CORE_0_5_0_1_3_RCGConnectorRegistry.md
sub_nodes: []
---

# CORE 0_5_0_1_3_1 — bind

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.bind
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

Upserts deduplicated `ConnectorBinding` rows in `RCGConnectorRegistry` with `O(1)` `outgoing()`/`incoming()` index maintenance, plus `ingest_line_relational_graph(...)` across canonical typed edges (`sub_node_of`, `co_node_of`, `specifies`, `data_for`, `depends_on`, `shared_interface`, `m3b_vs_m3c_conflict`, `blames_sub_node`, `falsified_by` alongside Line-Node relations).

## rcg_reads_and_writes

- **Reads:** Registered `self.connectors`, `self._binding_key_idx`, and optionally `RCGLineRelationalGraph` (`line_nodes`, `edges`, `node_id`).
- **Writes:** Appends or updates `self.bindings`, updates `self._binding_key_idx[(cid, src, dst)]`, and appends binding slot indices into `self._out_idx[src]` and `self._in_idx[dst]`.

## algorithm_and_branching

1. Resolve `cid = self.resolve_connector_id(connector_id_or_slug)`. If `cid not in self.connectors`, raise `KeyError`.
2. Normalize `src = str(src_node_id)`, `dst = str(dst_node_id)`, `key = (cid, src, dst)`.
3. **Deduplication Update Branch:** If `existing_idx = self._binding_key_idx.get(key)` is not `None`, update `b = self.bindings[existing_idx]` with `b.pyramid_weight = round(float(pyramid_weight), 6)`, update `commit_epoch` if non-empty, update `instance_payload_ref` if non-empty, and return `b`.
4. **Insert Branch:** Create `ConnectorBinding`, append to `self.bindings` at `idx = len(self.bindings) - 1`, record `self._binding_key_idx[key] = idx`, `self._out_idx.setdefault(src, []).append(idx)`, `self._in_idx.setdefault(dst, []).append(idx)`, and return `binding`.
5. `outgoing(node_id)` / `incoming(node_id)` resolve `[self.bindings[i] for i in self._out_idx.get(str(node_id), ())]` (resp. `_in_idx`) in `O(deg)`.
6. `ingest_line_relational_graph(line_graph, commit_epoch='')` binds `@rcg/line/<fn_node>/L<lineno>` -> `fn_node` via `sub_node_of` and maps line edges via `rel_map` (`data_flow_to` -> `defines_to_uses_var`, etc.), falling back to `resolve_connector_id(edge.relation)` if registered else `'defines_to_uses_var'`.

## edge_cases_and_invariants

- **No Duplicate `(connector_id, src_node_id, dst_node_id)` Rows:** Repeated `bind` calls with the same triple update the existing slot in place, preserving `_out_idx`/`_in_idx` integrity.
- **Empty Optional Fields Preserved on Update:** Updating `pyramid_weight` with empty `commit_epoch=''` or `instance_payload_ref=''` never clobbers previously recorded provenance.

## design

```yaml
inputs:
  - name: "connector_id_or_slug"
    type: "str"
  - name: "src_node_id"
    type: "str"
  - name: "dst_node_id"
    type: "str"
  - name: "pyramid_weight"
    type: "float"
    default: 1.0
  - name: "commit_epoch"
    type: "str"
    default: ""
  - name: "instance_payload_ref"
    type: "str"
    default: ""
outputs:
  - name: "return"
    type: "ConnectorBinding"
raises:
  - KeyError
```

```python
def bind(
    self,
    connector_id_or_slug: str,
    src_node_id: str,
    dst_node_id: str,
    *,
    pyramid_weight: float = 1.0,
    commit_epoch: str = "",
    instance_payload_ref: str = "",
) -> ConnectorBinding:
def outgoing(self, node_id: str) -> List[ConnectorBinding]: ...
def incoming(self, node_id: str) -> List[ConnectorBinding]: ...
def ingest_line_relational_graph(self, line_graph: RCGLineRelationalGraph, *, commit_epoch: str = "") -> int: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
