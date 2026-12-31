---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector

1. **Shared Archetype & Binding Compactness:** Deterministic unit tests verify `RCGConnectorRegistry` stores each relational archetype once, deduplicates `(connector_id, src_node_id, dst_node_id)` bindings via `__slots__` `ConnectorBinding` rows, achieves >=65% byte reduction via `measure_space_efficiency()`, and persists/reloads cleanly from `RCG 1`.
2. **Typed Structural, Dependency, Conflict & Blame Edges:** Automated tests verify `M1` emits `sub_node_of`/`co_node_of`/`specifies`/`data_for`, `M3A` emits `depends_on`/`shared_interface`, `M3C` writes `m3b_vs_m3c_conflict`, and `M4` writes `blames_sub_node` and `falsified_by` connectors mapped onto `VALID_EDGE_TYPES`.
3. **Learned Operator Hook Stability:** Unit tests verify `ConnectorOperatorHook.attach_learned_operator` / `detach_learned_operator` / `forward_latent` preserve identity-compatible `scalar_gain` and `residual_blend` fallback while sharing attached operators across every binding of an archetype with zero callable leakage on `to_dict()`.
