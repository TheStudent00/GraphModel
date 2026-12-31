---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator

1. **Star/Hub Active `RCG` & Strict Reference-Only Handoff Gate:** Verify all 5 modules (`M1`..`M5`) read from and write back into `[0_5_0]` via Write-Before-Send, `O(1)` `TwoRCGBridge.dereference_rcg_refs`, and `RCGReferenceEnvelope` handoffs passing `assert_reference_only_envelope` (`0` raw side-channel payloads; only `M1` entry and `M5` exit as outer-door exceptions).
2. **Active Circuit Context, Conflict & Blame Edge Gate:** Verify non-empty `circuit.received_context` consumption in `M3A`/`M3B`/`M3C`, direct `M3C` `ActiveRCGCircuit` queries, explicit `M3B`-vs-`M3C` conflict edges, and `M4` `blames_sub_node` routing.
3. **Zero-Leak & Full Cloud Tower Gate:** Verify `test_zero_task_leaks.py`, `test_prompt_template_canon.py`, `test_front_door_scanner.py`, and the complete `Research/pyramid_graph_model/` suite pass `100%` (`0` failed) on Cloud Tower (`tower-submit`), with `mind.run(...)` invoked strictly with `node_checks_map={}` and `root_checks_fn=None`.
4. **Stage-by-Stage Raw Intermediate `RCG`, Envelope-Transcript & Artifact Audit Gate:** Inspect `stage_messages.json` / `stage_messages_transcript.md`, raw saved RCG checkpoints, and raw `M1`..`M5` stage outputs on every live run before accepting it as healthy.
5. **Honest Post-Hoc Held-Out Scoreboard:** Grade assembled deliverables post-hoc on Cloud Tower and report exact `Run | N | Pass % | Full | Part | Zero` metrics alongside exact GPU model and precision mode.
