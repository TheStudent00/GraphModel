---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.record_mindseye_run_telemetry.check
---

# CHECK 0_5_0_0_1_9 — record_mindseye_run_telemetry

1. Verify `register_self_mind_subgraph` registers `@rcg/self/mind` and organ nodes with source SHA-256 hashes and populates `self._self_mind_registry`.
2. Verify `record_mindseye_run_telemetry` distinguishes `ON_TARGET`, `ETA_MISCALIBRATION`, `EXECUTION_INEFFICIENCY`, and `MIXED_DRIFT` and persists to `.mindseye/meta_runs.jsonl`.
3. Verify `component_versions`, `rcg_commit_sha`, `pass_rate`, `repair_efficiency`, and `changed_components` are preserved across consecutive runs.
