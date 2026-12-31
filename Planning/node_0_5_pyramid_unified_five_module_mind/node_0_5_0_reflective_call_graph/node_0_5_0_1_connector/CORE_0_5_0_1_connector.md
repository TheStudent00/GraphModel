---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: connector
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/CORE_0_5_0_1_connector.md
super_node:
    name: reflective_call_graph
    path: ../CORE_0_5_0_reflective_call_graph.md
sub_nodes:
    - name: ConnectorOperatorHook
      path: node_0_5_0_1_0_ConnectorOperatorHook/CORE_0_5_0_1_0_ConnectorOperatorHook.md
    - name: RCGConnector
      path: node_0_5_0_1_1_RCGConnector/CORE_0_5_0_1_1_RCGConnector.md
    - name: ConnectorBinding
      path: node_0_5_0_1_2_ConnectorBinding/CORE_0_5_0_1_2_ConnectorBinding.md
    - name: RCGConnectorRegistry
      path: node_0_5_0_1_3_RCGConnectorRegistry/CORE_0_5_0_1_3_RCGConnectorRegistry.md
    - name: _build_default_archetypes
      path: node_0_5_0_1_4__build_default_archetypes/CORE_0_5_0_1_4__build_default_archetypes.md
---

# CORE 0_5_0_1 — connector

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reflective_call_graph](../CORE_0_5_0_reflective_call_graph.md)

## sub_nodes

- [ConnectorOperatorHook](node_0_5_0_1_0_ConnectorOperatorHook/CORE_0_5_0_1_0_ConnectorOperatorHook.md) — Serialization-safe `@dataclass` operator slot attached to each `RCGConnector.operator_slot`.
- [RCGConnector](node_0_5_0_1_1_RCGConnector/CORE_0_5_0_1_1_RCGConnector.md) — First-class shared relational archetype `@dataclass` stored once per connector kind inside `RCGConnectorRegistry`.
- [ConnectorBinding](node_0_5_0_1_2_ConnectorBinding/CORE_0_5_0_1_2_ConnectorBinding.md) — Ultra-compact `__slots__` directed endpoint binding linking `src_node_id` -> `dst_node_id` via a shared `@rcg/connector/<slug>` reference (`connector_id`), carrying only instance-specific `pyramid_weight`, `commit_epoch`, and `instance_payload_ref` so dense multi-hundred-line graphs incur minimal memory and wire overhead.
- [RCGConnectorRegistry](node_0_5_0_1_3_RCGConnectorRegistry/CORE_0_5_0_1_3_RCGConnectorRegistry.md) — Central registry storing shared `RCGConnector` archetypes once in `connectors: Dict[str, RCGConnector]` and compact `ConnectorBinding` instances in `bindings: List[ConnectorBinding]`, backed by `_binding_key_idx` for deduplication and `_out_idx` / `_in_idx` for `O(1)` adjacency index maintenance (`outgoing()`, `incoming()`).
- [_build_default_archetypes](node_0_5_0_1_4__build_default_archetypes/CORE_0_5_0_1_4__build_default_archetypes.md) — Factory function returning the canonical list of built-in `RCGConnector` archetypes for the `Reflective Call Graph` (`guards_reachability_of`, `shadows_reachability_of`, `defines_to_uses_var`, `produces_input_for_conode`, `overrides_local_scope_of`, `missing_delegation_to`, `falsifies_candidate`, `verifies_contract`, `sub_node_of`, `fault_converges_on`), extensible in Phase B for `specifies`, `data_for`, `depends_on`, `shared_interface`, `m3b_vs_m3c_conflict`, `blames_sub_node`, and `falsified_by`.

## definition

Shared typed `Reflective Call Graph` (`RCG`) connector archetypes, ultra-compact `__slots__` endpoint bindings, and pluggable learned operator hooks (`Research/pyramid_graph_model/rcg/connector.py`; compat `Research/pyramid_graph_model/rcg_connectors.py`). Separates shared `@rcg/connector/<archetype_slug>` archetype specifications (semantic rule, transformation contract, 7-axis certainty profile, and `ConnectorOperatorHook`) from lightweight `ConnectorBinding` records so large Line-Node and multi-module RCG circuits avoid `O(|E|)` metadata duplication while sharing Horizon-3 learned relational operators across every binding of an archetype.

## rcg_reads_and_writes

- **Reads:** `@rcg/connector/<slug>` archetypes, `2D`/`3D` `LosslessPyramidResult` grid handles (`z0_grid_handles`, `leaf_handles`, `relevance_gains`) or pairwise interaction tuples, `RCGLineRelationalGraph` edges, and `RCG 1` `.rcg_connectors.json` archives.
- **Writes:** Shared `RCGConnector` definitions in `RCGConnectorRegistry.connectors`, deduplicated `ConnectorBinding` rows keyed by `(connector_id, src_node_id, dst_node_id)` with `O(1)` `_out_idx`/`_in_idx` adjacency lists, evaluated `MultiAxisInputCertainty` (`[0_5_0_3]`) outputs, and deterministic shared-wire `RCG 1` JSON payloads.

## algorithm_and_branching

1. Initialize `RCGConnectorRegistry` via `with_default_archetypes()` (calling `_build_default_archetypes()`) or `load_connectors(path)`.
2. Register or retrieve shared `@rcg/connector/<slug>` archetypes (`RCGConnector`) carrying a `ConnectorOperatorHook` slot and `base_certainty_profile`.
3. Bind arbitrary `@rcg/...` endpoints via `bind(...)`, `establish_connectors_from_pyramid(...)`, or `ingest_line_relational_graph(...)`, deduplicating on `(connector_id, src_node_id, dst_node_id)` and keeping `O(deg)` outgoing/incoming lookups.
4. Evaluate `[0_5_0_3]` 7-axis certainty per binding via `evaluate_binding_7axis_certainty(...)`, transport latent vectors through `ConnectorOperatorHook.forward_latent(...)`, and synchronize bidirectionally with `ActiveRCGCircuit` (`[0_5_0_2_1]`).

## edge_cases_and_invariants

- **Zero `O(|E|)` Metadata Duplication:** Shared semantic rules, certainty profiles, and operator hooks live once per archetype in `RCGConnectorRegistry.connectors`; bindings carry only 6 `__slots__` fields.
- **Canonical `VALID_EDGE_TYPES` Gate:** Every `RCGConnector.circuit_edge_type` must belong to `('calls', 'sub_node_of', 'co_node_of', 'verifies', 'falsifies')`; invalid edge types raise `ValueError`.
- **Lexical & Serialization Safety:** Runtime callables (`_custom_fn`) are never serialized to `RCG 1`; all terminology strictly uses `super_node`, `node`, `sub_node`, and `co-node`.

## design

```yaml
sub_nodes:
  - ConnectorOperatorHook
  - RCGConnector
  - ConnectorBinding
  - RCGConnectorRegistry
  - _build_default_archetypes
co_nodes:
  - graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
  - graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
  - graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
  - graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
```

```python
VALID_EDGE_TYPES: Tuple[str, ...] = ("calls", "sub_node_of", "co_node_of", "verifies", "falsifies")
def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float: ...
class ConnectorOperatorHook: ...
class RCGConnector: ...
class ConnectorBinding: ...
def _build_default_archetypes() -> List[RCGConnector]: ...
class RCGConnectorRegistry: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
