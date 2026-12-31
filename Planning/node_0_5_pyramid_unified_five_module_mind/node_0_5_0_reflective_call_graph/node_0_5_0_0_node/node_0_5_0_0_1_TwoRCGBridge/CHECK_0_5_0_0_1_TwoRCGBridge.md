---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.check
---

# CHECK 0_5_0_0_1 — TwoRCGBridge

1. Verify `TwoRCGBridge.__init__` creates `archive_root`, initializes `vault`, `adapter`, `circuit`, `epistemic`, `git_axis`, `meta_ledger`, and `connector_registry` cleanly.
2. Verify `build_active_rcg2_context` executes 2-round `ActiveRCGCircuit.propagate_messages`, applies `query_sig64` boost `(1.0 + 0.35 * sim)`, and returns `prose_leaked == False`.
3. Verify `persist_connector_registry` round-trips `.rcg_connectors.json` across fresh `TwoRCGBridge` instances.
