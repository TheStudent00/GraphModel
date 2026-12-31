---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.ingest_outer_door_input.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.ingest_outer_door_input

1. Write-Before-Send invariant: `@rcg/input_analysis/apex`, `@rcg/input_analysis/overview`, every concept/section/data node, live `RCG 2` glossary handles, and `sub_node_of`/`co_node_of`/`specifies`/`data_for` edges exist in `bridge` BEFORE `build_reference_envelope` runs.
2. Outbound `M1 -> M2` `RCGReferenceEnvelope` passes `assert_reference_only_envelope(env, bridge=bridge, verify_registered=True)` with zero raw prose or fixture payloads.
3. Long specifications (`> 2500` chars) preserve 100% of sections (`task_spec_chars == len(task_spec)`) and trigger `cache_hit=True` on repeated identical calls when handles remain live.
