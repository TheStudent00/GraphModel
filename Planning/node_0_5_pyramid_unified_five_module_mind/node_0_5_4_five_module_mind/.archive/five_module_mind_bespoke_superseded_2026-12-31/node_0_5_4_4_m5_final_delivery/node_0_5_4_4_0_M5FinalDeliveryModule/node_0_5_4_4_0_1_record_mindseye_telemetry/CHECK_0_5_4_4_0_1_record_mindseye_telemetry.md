---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.M5FinalDeliveryModule.record_mindseye_telemetry.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.M5FinalDeliveryModule.record_mindseye_telemetry

1. Verify `record_mindseye_telemetry` initializes `.git` if missing, commits `rcg-stage: m5_done`, and registers all `_MIND_ORGAN_FILES` + variants under `@rcg/self/mind/*` with SHA-256 hashes.
2. Verify `ETA_MISCALIBRATION` is emitted when `wasted_retry_steps == 0` and `actual_total_steps > projected_total`, whereas `EXECUTION_INEFFICIENCY` is emitted when `wasted_retry_steps > 0` within `eta_build + buffer`.
3. Verify multi-run comparisons in `.mindseye/meta_runs.jsonl` accurately emit `BASELINE_ESTABLISHED`, `IMPROVED`, `NON_REGRESSING`, and `REGRESSED`.
