---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnector
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: RCGConnector
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_1_RCGConnector/CORE_0_5_0_1_1_RCGConnector.md
super_node:
    name: connector
    path: ../CORE_0_5_0_1_connector.md
sub_nodes: []
---

# CORE 0_5_0_1_1 — RCGConnector

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnector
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

First-class shared relational archetype `@dataclass` stored once per connector kind inside `RCGConnectorRegistry`. Encapsulates the canonical `@rcg/connector/<archetype_slug>` URI, underlying `ActiveRCGCircuit` `circuit_edge_type`, `semantic_rule`, `transformation_contract`, `default_source_kind` for 7-axis certainty scoring, `base_certainty_profile`, and a shared `ConnectorOperatorHook` slot.

## rcg_reads_and_writes

- **Reads:** `VALID_EDGE_TYPES`, `ConnectorOperatorHook.from_dict`, and serialized archetype dictionaries during `RCG 1` load.
- **Writes:** Normalized `@rcg/connector/<archetype_slug>` IDs during `__post_init__` and full archetype JSON dictionaries via `to_dict()` for single-copy storage in `RCGConnectorRegistry`.

## algorithm_and_branching

1. Construct dataclass with `connector_id`, `archetype_slug`, `circuit_edge_type`, `semantic_rule`, `transformation_contract`, `default_source_kind`, `base_certainty_profile: Dict[str, Any] = field(default_factory=dict)`, and `operator_slot: ConnectorOperatorHook = field(default_factory=ConnectorOperatorHook)`.
2. In `__post_init__()`: verify `self.circuit_edge_type in VALID_EDGE_TYPES`; if invalid, raise `ValueError`. Then if `not self.connector_id.startswith('@rcg/connector/')`, normalize `self.connector_id = f'@rcg/connector/{self.archetype_slug}'`.
3. In `to_dict()`: serialize all 8 fields, shallow-copying `base_certainty_profile` via `dict(...)` and delegating `operator_slot.to_dict()`.
4. In `from_dict(data)`: reconstruct `RCGConnector` with `ConnectorOperatorHook.from_dict(dict(data.get('operator_slot') or {}))`.

## edge_cases_and_invariants

- **Edge-Type Whitelist:** `circuit_edge_type` is strictly restricted to `('calls', 'sub_node_of', 'co_node_of', 'verifies', 'falsifies')`; Phase B canonical connectors (`specifies`, `data_for`, `depends_on`, `shared_interface`, `m3b_vs_m3c_conflict`, `blames_sub_node`, `falsified_by`) map onto these 5 `circuit_edge_type` primitives while retaining distinct `@rcg/connector/<slug>` identities.
- **URI Prefix Normalization:** Any raw `connector_id` missing `@rcg/connector/` is deterministically canonicalized to `@rcg/connector/<archetype_slug>` in `__post_init__`.

## design

```yaml
decorator: "dataclass"
bases: []
inputs:
  - name: "connector_id"
    type: "str"
  - name: "archetype_slug"
    type: "str"
  - name: "circuit_edge_type"
    type: "str"
  - name: "semantic_rule"
    type: "str"
  - name: "transformation_contract"
    type: "str"
  - name: "default_source_kind"
    type: "str"
  - name: "base_certainty_profile"
    type: "Dict[str, Any]"
    default: "{}"
  - name: "operator_slot"
    type: "ConnectorOperatorHook"
    default: "ConnectorOperatorHook()"
outputs:
  - name: "to_dict"
    type: "Dict[str, Any]"
  - name: "from_dict"
    type: "RCGConnector"
raises:
  - ValueError
```

```python
@dataclass
class RCGConnector:
    connector_id: str
    archetype_slug: str
    circuit_edge_type: str
    semantic_rule: str
    transformation_contract: str
    default_source_kind: str
    base_certainty_profile: Dict[str, Any] = field(default_factory=dict)
    operator_slot: ConnectorOperatorHook = field(default_factory=ConnectorOperatorHook)
    def __post_init__(self) -> None: ...
    def to_dict(self) -> Dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RCGConnector": ...
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
