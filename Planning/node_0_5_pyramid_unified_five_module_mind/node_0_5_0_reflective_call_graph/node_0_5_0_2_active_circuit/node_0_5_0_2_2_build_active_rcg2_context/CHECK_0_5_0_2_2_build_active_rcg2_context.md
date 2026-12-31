---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.build_active_rcg2_context.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.build_active_rcg2_context

1. `build_active_rcg2_context` invokes `circuit.propagate_messages(rounds=2, ...)` when focal nodes exist in `circuit.headers`.
2. Returned dict contains `latent_ids`, `latent_gains`, `headers` (each with `multi_axis_certainty`), `received_context`, and `prose_leaked is False`.
3. When `query_sig64` matches a node's `key_sig64`, its `latent_gains[lid]` increases proportionally to `1.0 + 0.35 * sim`.
4. When connected `sub_node` / `co-node` facts exist in `circuit`, `received_context` for the focal node is non-empty and consumed by `M3A`/`M3B`/`M3C`.
