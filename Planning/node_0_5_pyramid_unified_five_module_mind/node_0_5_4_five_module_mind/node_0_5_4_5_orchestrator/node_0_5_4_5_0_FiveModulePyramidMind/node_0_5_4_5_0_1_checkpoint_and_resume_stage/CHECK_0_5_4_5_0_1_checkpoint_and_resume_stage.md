---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.checkpoint_and_resume_stage.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.checkpoint_and_resume_stage

1. Verify `checkpoint_and_resume_stage` writes `stage_01_m1.json` + `_kv.json`, `stage_02_m2.json`, `stage_03a`/`stage_03b` + `_kv.json`, and `stage_04_wave_*` atomically, and rejects resume when `spec_sha256` differs.
2. Verify remote KV restore calls `import_handles_snapshot` and falls back to `rehydrated_grounding_only=True` when tunnel handles expired.
