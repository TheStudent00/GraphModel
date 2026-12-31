---
id: graph_model.pyramid_unified_five_module_mind.five_module_pyramid_mind.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_pyramid_mind

1. **Star/Hub Active RCG & Strict Reference-Only Handoff Gate:** Verify all 5 modules (`M1`, `M2`, `M3A`/`M3B`/`M3C`, `M4`, `M5`) read from and write back into the Central Active RCG Hub (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`) via Write-Before-Send, `O(1)` `TwoRCGBridge.dereference_rcg_refs`, and strictly `RCGReferenceEnvelope` handoffs passing `assert_reference_only_envelope` (`0` raw side-channel payloads; only `M1` entry and `M5` exit as outer-door exceptions).
2. **Active Circuit Context, Conflict & Blame Edge Gate:** Verify non-empty `circuit.received_context` consumption in `M3A`, `M3B`, and `M3C`, active `M3C` `ActiveRCGCircuit` queries, live typed `RCGConnector` edges, explicit `M3B`-vs-`M3C` conflict edges when discrepancies occur, and `M4` blame routing along typed `RCGConnector` edges.
3. **Zero-Leak & Full Cloud Tower Gate:** Verify `test_zero_task_leaks.py`, `test_prompt_template_canon.py`, `test_front_door_scanner.py`, and the complete `Research/pyramid_graph_model/` suite pass `100%` (`0` failed) on Cloud Tower (`tower-submit`), with `mind.run(...)` invoked strictly with `node_checks_map={}` and `root_checks_fn=None`.
4. **Stage-by-Stage Raw Intermediate RCG, Envelope-Transcript & Artifact Audit Gate:** On every live run, inspect `stage_messages.json` / `stage_messages_transcript.md` (verifying `assert_reference_only_envelope` compliance at every handoff), raw saved RCG checkpoints, and raw module outputs at `M1`, `M2`, `M3A` (Pass 1 & Pass 2), `M3B` (each wave), `M3C` (authored `IO_CASES` & `ActiveRCGCircuit` traces), `M4` (verdicts, zero rubber-stamped helpers, & `0` LLM calls), and `M5` (strict `0/0` PlanPlan RCG 1 archive & `@rcg/self/mind/*` write-back) before accepting a run as healthy.
5. **Honest Post-Hoc Held-Out Scoreboard:** Grade assembled deliverables post-hoc on Cloud Tower and report exact `Run | N | Pass % | Full | Part | Zero` metrics alongside exact GPU model and precision mode.
