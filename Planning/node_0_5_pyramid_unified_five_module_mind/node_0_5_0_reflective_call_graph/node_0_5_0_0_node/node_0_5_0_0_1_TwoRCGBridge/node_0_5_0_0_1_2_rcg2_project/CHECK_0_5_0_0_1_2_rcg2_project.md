---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.rcg2_project.check
---

# CHECK 0_5_0_0_1_2 — rcg2_project

1. Inspect `mix_batch` payload for `role == 'rcg2_project'` and verify the `instruction` contains zero `'Summarize'` or `'Summary'` substrings (case-insensitive).
2. Verify first call encodes/mixes with `cache_hit=False`, and second call with live backend handle returns `cache_hit=True` and identical `latent_id` with `0` extra backend calls.
3. Verify `_is_handle_live` returns `False` when `backend` is `None` or `latent_id` is absent from both `local_handles` and `latent_store`, forcing re-materialization.
4. Verify `spec.negative_constraints` bind `'falsifies_candidate'` connectors with `certainty_u >= 0.88`.
