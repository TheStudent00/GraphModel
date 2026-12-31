---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.run_five_module_pipeline.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.run_five_module_pipeline

1. Verify `run_five_module_pipeline` passes `assert_zero_task_leaks()`, executes `M1 -> M2 -> M3A -> waves(M3B/M3C/M4) -> M5` centered on `[0_5_0]`, and keeps `node_checks_map={}` / `root_checks_fn=None` on zero-leak runs.
2. Verify `stop_after` (`m1_input`, `m2_coord`, `m3a`) halts cleanly at the exact requested boundary with valid partial `FiveModuleMindResult`.
3. Verify `CONFLICT_FLAGGED_M3B_VS_M3C` forces `root_verified=False` and routes `M5` to `ESCALATED_SOLVED_VS_OPEN`.
