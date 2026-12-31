---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit

1. **Registry-to-Circuit Projection Sync:** Deterministic tests verify `project_to_active_circuit` and `import_from_active_circuit` stay synchronized with zero dropped or duplicated edges.
2. **Active Propagation & Zero-Bypass `received_context` Consumption:** Automated tests verify `propagate_messages(rounds=2, ...)` populates neighbor `circuit.received_context` buffers, blocks falsified nodes from propagating positive beliefs, and surfaces non-empty `received_context` alongside `4D` KV handles/gains in `build_active_rcg2_context`.
3. **Selective Loading & Zero Falsified Gains:** `pyramid_zoom` achieves >=85% deep-load savings while preserving sacred `Rung 0` co-nodes, and `compute_kv_attention_gains` strictly zeros/damps falsified nodes.
