---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.register_node_and_edge
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: register_node_and_edge
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_2_active_circuit/node_0_5_0_2_0_ActiveRCGCircuit/node_0_5_0_2_0_0_register_node_and_edge/CORE_0_5_0_2_0_0_register_node_and_edge.md
super_node:
    name: ActiveRCGCircuit
    path: ../CORE_0_5_0_2_0_ActiveRCGCircuit.md
sub_nodes: []
---

# CORE 0_5_0_2_0_0 — register_node_and_edge

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.register_node_and_edge
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ActiveRCGCircuit](../CORE_0_5_0_2_0_ActiveRCGCircuit.md)

## sub_nodes

*(none — leaf node)*

## definition

Registers `WarmHeader` nodes, persists or buffers heavy deep payloads (`register_node`, `attach_deep_payload`, `_load_deep_for_node`), and adds deduplicated typed `EdgeRecord` connectors (`add_edge`) with 64-dim L2-normalized signature computation (`compute_key_sig64`, `_l2_normalize`).

## rcg_reads_and_writes

- **Reads:** `self.projection_matrix`, `self.headers`, `self.edges`, and `self.vault`.
- **Writes:** Inserts `WarmHeader` into `self.headers[node_id]`, persists deep payload to `self.vault.put_node(...)` (or `self._in_memory_deep[node_id]`), increments `self._deep_loads_total` on `_load_deep_for_node`, and inserts/updates `EdgeRecord` in `self.edges`.

## algorithm_and_branching

1. `register_node(...)`: compute `sig = _l2_normalize(key_sig64, 64)` if `key_sig64 is not None` else `compute_key_sig64(text_for_sig or node_id, self.projection_matrix)`. Create `WarmHeader` and store at `self.headers[node_id]`. If `deep_payload is not None`, call `self.attach_deep_payload(node_id, deep_payload)`.
2. `attach_deep_payload(node_id, payload)`: raise `KeyError` if `node_id not in self.headers`. If `self.vault` is attached, call `self.vault.put_node(...)` with `rung_band_from_certainty(hdr.certainty)` and `hdr.is_sacred_rung0`; else append `dict(payload)` to `self._in_memory_deep[node_id]`.
3. `_load_deep_for_node(node_id)`: increment `self._deep_loads_total += 1`; load from `self.vault.load_deep_payload(node_id)` if `self.vault is not None`, else copy dicts from `self._in_memory_deep.get(node_id, [])`.
4. `add_edge(src_id, dst_id, edge_type, weight=1.0, metadata=None)`: raise `KeyError` if either endpoint is missing from `self.headers`. Scan `self.edges` for matching `(src_id, dst_id, edge_type)`: if found, update `existing.weight = max(existing.weight, float(weight))` and merge `metadata`; else append `EdgeRecord`.

## edge_cases_and_invariants

- **Endpoint Existence Guard:** `add_edge` raises `KeyError` if `src_id` or `dst_id` is unregistered; `attach_deep_payload` raises `KeyError` if `node_id` is unregistered.
- **Edge Deduplication:** Duplicate `(src_id, dst_id, edge_type)` triples collapse cleanly via `max(weight)` and `metadata.update(...)`.
- **64-Dim Signature Normalization:** `_l2_normalize` pads/truncates to 64 dimensions and returns `[0.0] * 64` when `norm_sq <= 1e-12`.

## design

```yaml
inputs:
  - name: "node_id"
    type: "str"
  - name: "designation"
    type: "str"
    default: "node"
  - name: "text_for_sig"
    type: "str"
    default: ""
  - name: "key_sig64"
    type: "Optional[Sequence[float]]"
    default: null
  - name: "certainty"
    type: "float"
    default: 0.5
  - name: "mismatch_tension"
    type: "float"
    default: 0.0
  - name: "archetype_ptr"
    type: "str"
    default: "shared_code_archetype"
  - name: "status"
    type: "str"
    default: "pending"
  - name: "metadata"
    type: "Optional[Dict[str, Any]]"
    default: null
  - name: "deep_payload"
    type: "Optional[Dict[str, Any]]"
    default: null
outputs:
  - name: "register_node"
    type: "WarmHeader"
  - name: "add_edge"
    type: "EdgeRecord"
  - name: "_load_deep_for_node"
    type: "List[Dict[str, Any]]"
raises:
  - KeyError
  - ValueError
```

```python
def register_node(self, node_id: str, designation: str = 'node', text_for_sig: str = '', key_sig64: Optional[Sequence[float]] = None, certainty: float = 0.5, mismatch_tension: float = 0.0, archetype_ptr: str = 'shared_code_archetype', status: str = 'pending', metadata: Optional[Dict[str, Any]] = None, deep_payload: Optional[Dict[str, Any]] = None) -> WarmHeader: ...
def attach_deep_payload(self, node_id: str, payload: Dict[str, Any]) -> None: ...
def _load_deep_for_node(self, node_id: str) -> List[Dict[str, Any]]: ...
def add_edge(self, src_id: str, dst_id: str, edge_type: str, weight: float = 1.0, metadata: Optional[Dict[str, Any]] = None) -> EdgeRecord: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/active_circuit.py (compat: Research/proto_graph_model/active_rcg_circuit.py)`.
