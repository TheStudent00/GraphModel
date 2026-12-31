---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.register_data_artifact.check
---

# CHECK 0_5_0_0_1_5 — register_data_artifact

1. Verify `register_data_artifact` writes `archive_root/data_artifacts/<safe_slug>.json`, populates `_data_artifact_symbols`, registers `WarmHeader` with `certainty_u=0.95`, and returns `node_id`, `name`, `latent_id`, `glossary_term`, `artifact_path`.
2. Verify `data_for` connector binding links the artifact `node_id` cleanly in `ActiveRCGCircuit` / `connector_registry`.
3. Verify `scan_input_glossary_and_rcg_matches` surfaces the artifact via `+0.35` `sym_bonus` when a query mentions one of its `worked_examples_by_symbol` keys.
