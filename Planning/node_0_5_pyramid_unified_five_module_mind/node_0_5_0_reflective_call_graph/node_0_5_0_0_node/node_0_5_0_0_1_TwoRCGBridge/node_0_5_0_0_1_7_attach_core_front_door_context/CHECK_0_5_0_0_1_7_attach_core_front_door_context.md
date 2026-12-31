---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.attach_core_front_door_context.check
---

# CHECK 0_5_0_0_1_7 — attach_core_front_door_context

1. Verify `E4b` formatting emits `foundational` for `cert >= 0.80`, `working note` for `0.50 <= cert < 0.80`, `unverified draft` for `cert < 0.50`, and `, disputed — needs verification: <reason>` when disputed.
2. Verify calling `attach_core_front_door_context` twice is strictly idempotent (`fd2['enriched_text'] == fd1['enriched_text']`, `fd2['ingested_glossary'] == []`, header count == 1).
3. Verify `exclude_node_ids` suppresses excluded nodes from `matched_node_ids` and `Prior Notes:`.
