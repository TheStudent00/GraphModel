---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorBinding
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: ConnectorBinding
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_2_ConnectorBinding/CORE_0_5_0_1_2_ConnectorBinding.md
super_node:
    name: connector
    path: ../CORE_0_5_0_1_connector.md
sub_nodes: []
---

# CORE 0_5_0_1_2 — ConnectorBinding

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorBinding
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [connector](../CORE_0_5_0_1_connector.md)

## sub_nodes

*(none — leaf node)*

## definition

Ultra-compact `__slots__` directed endpoint binding linking `src_node_id` -> `dst_node_id` via a shared `@rcg/connector/<slug>` reference (`connector_id`), carrying only instance-specific `pyramid_weight`, `commit_epoch`, and `instance_payload_ref` so dense multi-hundred-line graphs incur minimal memory and wire overhead.

## rcg_reads_and_writes

- **Reads:** Interned index maps `connector_to_idx` and `node_to_idx` during `to_compact_row(...)` wire encoding.
- **Writes:** Compact integer-indexed row `[connector_idx, src_idx, dst_idx, pyramid_weight, ...]` or 6-key JSON dictionary via `to_dict()`.

## algorithm_and_branching

1. Define `__slots__ = ('connector_id', 'src_node_id', 'dst_node_id', 'pyramid_weight', 'commit_epoch', 'instance_payload_ref')`.
2. `__init__` coerces strings, defaults `pyramid_weight=1.0`, `commit_epoch=''`, `instance_payload_ref=''`, and rounds `self.pyramid_weight = round(float(pyramid_weight), 6)`.
3. `key()` returns `(self.connector_id, self.src_node_id, self.dst_node_id)` for O(1) registry deduplication.
4. `to_compact_row(connector_to_idx, node_to_idx)` encodes `[connector_to_idx[connector_id], node_to_idx[src_node_id], node_to_idx[dst_node_id], round(self.pyramid_weight, 6)]`, appending `commit_epoch` if either `commit_epoch` or `instance_payload_ref` is non-empty, and appending `instance_payload_ref` if non-empty.
5. `to_dict()` / `from_dict(data)` serialize and deserialize all 6 slot attributes.

## edge_cases_and_invariants

- **Memory Footprint Invariant:** `__slots__` eliminates per-instance `__dict__` allocation across large `Line-Node` graphs (`>110` bindings per function).
- **Compact Row Trailing Truncation:** Trailing empty `commit_epoch` and `instance_payload_ref` are omitted from `to_compact_row` unless needed to preserve positional alignment (`instance_payload_ref` requires `commit_epoch` slot first).

## design

```yaml
bases: []
inputs:
  - name: "connector_id"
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
  - name: "key"
    type: "Tuple[str, str, str]"
  - name: "to_compact_row"
    type: "List[Any]"
  - name: "to_dict"
    type: "Dict[str, Any]"
  - name: "from_dict"
    type: "ConnectorBinding"
raises:
  - KeyError
```

```python
class ConnectorBinding:
    __slots__ = ("connector_id", "src_node_id", "dst_node_id", "pyramid_weight", "commit_epoch", "instance_payload_ref")
    def __init__(self, connector_id: str, src_node_id: str, dst_node_id: str, pyramid_weight: float = 1.0, commit_epoch: str = "", instance_payload_ref: str = "") -> None: ...
    def key(self) -> Tuple[str, str, str]: ...
    def to_compact_row(self, connector_to_idx: Dict[str, int], node_to_idx: Dict[str, int]) -> List[Any]: ...
    def to_dict(self) -> Dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConnectorBinding": ...
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
