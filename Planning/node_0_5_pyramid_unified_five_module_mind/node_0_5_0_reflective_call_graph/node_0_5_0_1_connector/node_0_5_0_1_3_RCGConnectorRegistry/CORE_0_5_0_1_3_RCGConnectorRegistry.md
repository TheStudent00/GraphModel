---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: RCGConnectorRegistry
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_3_RCGConnectorRegistry/CORE_0_5_0_1_3_RCGConnectorRegistry.md
super_node:
    name: connector
    path: ../CORE_0_5_0_1_connector.md
sub_nodes:
    - name: register_connector
      path: node_0_5_0_1_3_0_register_connector/CORE_0_5_0_1_3_0_register_connector.md
    - name: bind
      path: node_0_5_0_1_3_1_bind/CORE_0_5_0_1_3_1_bind.md
    - name: establish_connectors_from_pyramid
      path: node_0_5_0_1_3_2_establish_connectors_from_pyramid/CORE_0_5_0_1_3_2_establish_connectors_from_pyramid.md
    - name: evaluate_binding_7axis_certainty
      path: node_0_5_0_1_3_3_evaluate_binding_7axis_certainty/CORE_0_5_0_1_3_3_evaluate_binding_7axis_certainty.md
    - name: save_and_load_connectors
      path: node_0_5_0_1_3_4_save_and_load_connectors/CORE_0_5_0_1_3_4_save_and_load_connectors.md
---

# CORE 0_5_0_1_3 — RCGConnectorRegistry

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [connector](../CORE_0_5_0_1_connector.md)

## sub_nodes

- [register_connector](node_0_5_0_1_3_0_register_connector/CORE_0_5_0_1_3_0_register_connector.md) — Registers, normalizes, and retrieves shared `RCGConnector` archetypes (`with_default_archetypes`, `register_connector`, `resolve_connector_id`, `get_connector`) under canonical `@rcg/connector/<slug>` keys.
- [bind](node_0_5_0_1_3_1_bind/CORE_0_5_0_1_3_1_bind.md) — Upserts deduplicated `ConnectorBinding` rows in `RCGConnectorRegistry` with `O(1)` `outgoing()`/`incoming()` index maintenance, plus `ingest_line_relational_graph(...)` across canonical typed edges (`sub_node_of`, `co_node_of`, `specifies`, `data_for`, `depends_on`, `shared_interface`, `m3b_vs_m3c_conflict`, `blames_sub_node`, `falsified_by` alongside Line-Node relations).
- [establish_connectors_from_pyramid](node_0_5_0_1_3_2_establish_connectors_from_pyramid/CORE_0_5_0_1_3_2_establish_connectors_from_pyramid.md) — Extracts weighted pairwise `ConnectorBinding` instances from `2D`/`3D` `LosslessPyramidResult` objects (`z0_grid_handles`, `leaf_handles`, `relevance_gains`) or explicit `(src, dst, score[, archetype])` interaction tuples, pruning weak pairs below `min_weight=0.05`.
- [evaluate_binding_7axis_certainty](node_0_5_0_1_3_3_evaluate_binding_7axis_certainty/CORE_0_5_0_1_3_3_evaluate_binding_7axis_certainty.md) — Evaluates the `[0_5_0_3]` 7-axis mechanical certainty profile (`MultiAxisInputCertainty`) on a `ConnectorBinding` by coupling its shared `RCGConnector.base_certainty_profile` with live `ActiveRCGCircuit` hop topology, git commit freshness, local scope contract overrides, and verification check counts.
- [save_and_load_connectors](node_0_5_0_1_3_4_save_and_load_connectors/CORE_0_5_0_1_3_4_save_and_load_connectors.md) — Compact shared-wire and `RCG 1` JSON persistence suite (`_to_shared_wire_payload`, `measure_space_efficiency`, `to_dict`, `from_dict`, `save_connectors`, `load_connectors`) guaranteeing deterministic git-friendly serialization (`schema_version='rcg_connectors_v1'`) with zero `O(|E|)` archetype duplication.

## definition

Central registry storing shared `RCGConnector` archetypes once in `connectors: Dict[str, RCGConnector]` and compact `ConnectorBinding` instances in `bindings: List[ConnectorBinding]`, backed by `_binding_key_idx` for deduplication and `_out_idx` / `_in_idx` for `O(1)` adjacency index maintenance (`outgoing()`, `incoming()`).

## rcg_reads_and_writes

- **Reads:** `@rcg/connector/<slug>` archetype definitions, `2D`/`3D` pyramid handles/pairs, `RCGLineRelationalGraph`, `ActiveRCGCircuit`, and `RCG 1` JSON files.
- **Writes:** `self.connectors`, `self.bindings`, `self._binding_key_idx`, `self._out_idx`, `self._in_idx`, `MultiAxisInputCertainty` (`[0_5_0_3]`), and `.rcg_connectors.json` in `RCG 1`.

## algorithm_and_branching

1. Construct empty state (`connectors`, `bindings`, `_binding_key_idx`, `_out_idx`, `_in_idx`) or populate canonical archetypes via `with_default_archetypes()`.
2. Normalize slugs to `@rcg/connector/<slug>` via `resolve_connector_id` and look up archetypes in `O(1)`.
3. Upsert bindings via `bind`, `establish_connectors_from_pyramid`, or `ingest_line_relational_graph`, updating `_binding_key_idx`, `_out_idx`, and `_in_idx`.
4. Evaluate `[0_5_0_3]` 7-axis certainty per binding, project/import against `ActiveRCGCircuit` (`[0_5_0_2_1]`), and persist/reload via `save_connectors` / `load_connectors`.

## edge_cases_and_invariants

- **Index Consistency Invariant:** Every index in `_out_idx[src]` and `_in_idx[dst]` corresponds 1-to-1 with `_binding_key_idx[(cid, src, dst)]` and `bindings[idx]`.
- **Strict Unregistered Guard:** Binding an unregistered `@rcg/connector/<slug>` raises `KeyError` rather than silently inventing unvalidated archetypes.

## design

```yaml
bases: []
inputs: []
outputs:
  - name: "connectors"
    type: "Dict[str, RCGConnector]"
  - name: "bindings"
    type: "List[ConnectorBinding]"
sub_nodes:
  - register_connector
  - bind
  - establish_connectors_from_pyramid
  - evaluate_binding_7axis_certainty
  - save_and_load_connectors
```

```python
class RCGConnectorRegistry:
    def __init__(self) -> None:
        self.connectors: Dict[str, RCGConnector] = {}
        self.bindings: List[ConnectorBinding] = []
        self._binding_key_idx: Dict[Tuple[str, str, str], int] = {}
        self._out_idx: Dict[str, List[int]] = {}
        self._in_idx: Dict[str, List[int]] = {}
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
