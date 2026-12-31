---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule

1. `M1InputAnalysisModule.__init__` initializes `LosslessTrinity('input_analysis', section_size=480, local_depth=1, pyramid_basis='2d', recurrent_steps=4)` and an empty `_replay_cache`.
2. Replay cache hits verify `apex_handle.latent_id` remains live in `backend.local_handles` or `backend.latent_store` before returning `cache_hit=True`.
3. All three folder-backed methods (`isolate_rules_vs_verbatim_data`, `extract_overview_concepts_and_glossary`, `ingest_outer_door_input`) execute without mutating external caller strings or emitting raw prose beyond `M1`.
