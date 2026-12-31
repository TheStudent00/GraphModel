---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.register_connector
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: register_connector
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_3_RCGConnectorRegistry/node_0_5_0_1_3_0_register_connector/CORE_0_5_0_1_3_0_register_connector.md
super_node:
    name: RCGConnectorRegistry
    path: ../CORE_0_5_0_1_3_RCGConnectorRegistry.md
sub_nodes: []
---

# CORE 0_5_0_1_3_0 — register_connector

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.register_connector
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

Registers, normalizes, and retrieves shared `RCGConnector` archetypes (`with_default_archetypes`, `register_connector`, `resolve_connector_id`, `get_connector`) under canonical `@rcg/connector/<slug>` keys.

## rcg_reads_and_writes

- **Reads:** `self.connectors`, `_build_default_archetypes()`, and caller slug or `@rcg/connector/<slug>` strings.
- **Writes:** Inserts or updates `self.connectors[connector.connector_id] = connector`.

## algorithm_and_branching

1. `with_default_archetypes(cls)`: instantiate `reg = cls()`, iterate `_build_default_archetypes()`, and call `reg.register_connector(conn)` for each archetype.
2. `register_connector(connector)`: store `self.connectors[connector.connector_id] = connector` and return `connector`.
3. `resolve_connector_id(connector_id_or_slug)`: strip whitespace (`raw = str(connector_id_or_slug).strip()`); if `raw.startswith('@rcg/connector/')`, return `raw`; else return `f'@rcg/connector/{raw}'`.
4. `get_connector(connector_id_or_slug)`: resolve `cid`, raise `KeyError(f'Unknown RCGConnector archetype: {cid}')` if absent, else return `self.connectors[cid]`.

## edge_cases_and_invariants

- **Idempotent Archetype Upsert:** Re-registering an existing `connector_id` overwrites the shared archetype definition in place without invalidating existing `ConnectorBinding` keys.
- **Slug/URI Equivalence:** Both `'verifies_contract'` and `'@rcg/connector/verifies_contract'` resolve to the exact same key.

## design

```yaml
inputs:
  - name: "connector"
    type: "RCGConnector"
outputs:
  - name: "return"
    type: "RCGConnector"
raises:
  - KeyError
```

```python
@classmethod
def with_default_archetypes(cls) -> "RCGConnectorRegistry": ...
def register_connector(self, connector: RCGConnector) -> RCGConnector: ...
def resolve_connector_id(self, connector_id_or_slug: str) -> str: ...
def get_connector(self, connector_id_or_slug: str) -> RCGConnector: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
