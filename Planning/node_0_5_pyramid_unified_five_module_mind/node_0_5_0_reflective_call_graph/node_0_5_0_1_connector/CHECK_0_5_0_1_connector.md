---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector

1. **Shared Archetype & Binding Compactness:** Deterministic unit tests verify `RCGConnectorRegistry` stores each relational archetype once, binds endpoints via compact `ConnectorBinding` rows, and persists/reloads cleanly from `RCG 1`.
2. **Typed Structural, Dependency, Conflict & Blame Edges:** Automated tests verify `M1` emits `sub_node_of`/`co_node_of`/`specifies`/`data_for`, `M3A` emits `depends_on`/`shared_interface`, `M3C` writes `m3b_vs_m3c_conflict`, and `M4` writes `blames_sub_node` and `falsified_by` connectors.
3. **Learned Operator Hook Stability:** Unit tests verify `ConnectorOperatorHook.attach_learned_operator` / `detach_learned_operator` / `forward_latent` preserve identity-compatible fallback today while exposing a clean interface for `[0_0_0]` and `[0_2_0]` operators with zero protocol rewrite.
