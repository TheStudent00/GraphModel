---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.check
---

# CHECK 0_5_0_0 — node

1. Verify every sub-node under `node_0_5_0_0_node/` is folder-backed with zero inline YAML sub-node blocks, pointing cleanly to `PlanPlanNodeSpec`, `TwoRCGBridge`, and `_strip_prior_notes_header`.
2. Verify automatic glossary ingestion & anti-pollution (`test_front_door_scanner.py`): explicit, NL, scoped-override, and signature definitions ingest cleanly while structural headings, harness metadata, truncated trailing colons, and prior-note headers are ignored.
3. Verify `G3` scoped override isolation: scoped overrides stay isolated to their owning `scope_node_id` and never leak into `@rcg/global` or unrelated `co-node` scopes.
4. Verify live `RCG 2` latent handle deduplication (`0` redundant backend encodes for repeated `(term_lower, scope_node_id, definition)` tuples) and canonical `E4b` formatting + idempotency.
5. Verify `TwoRCGBridge.dereference_rcg_refs` resolves `RCGReferenceEnvelope` `@rcg/...` IDs in `O(1)` in memory (`0` GPU encode calls) to KV handles, `1`-hop neighborhoods, `4D` `attention_gain_v1` weights, and propagated `circuit.received_context`.
6. Verify zero `'Summarize'`/`'Summary'` wording in `rcg2_project`, zero drifted RCG names, and zero forbidden socio-familial/mortal terms across the entire `node_0_5_0_0_node/` subtree.
