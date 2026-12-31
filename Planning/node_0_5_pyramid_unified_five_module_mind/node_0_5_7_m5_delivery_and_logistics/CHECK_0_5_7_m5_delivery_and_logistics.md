---
id: graph_model.pyramid_unified_five_module_mind.m5_delivery_and_logistics.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.m5_delivery_and_logistics

1. **Zero-LLM Settled-RCG Compilation & Exit Outer-Door Gate:** Verify `m5_llm_calls == 0` across `m5_delivery_report.py`, `mind_logistics.py`, and `planplan_rcg1_compiler.py` via static AST and runtime checks, confirming `M5` receives strictly settled `@rcg/...` references from `final_delivery_liaison` and compiles final output artifacts deterministically (the exit outer-door exception leaving `M5` to disk or post-hoc Cloud Tower verification).
2. **Strict `0/0` PlanPlan RCG 1 Archive Gate:** Run `plan.sh check --strict` and `plan.sh hygiene --strict` on every live emitted `PlanPlan` `RCG 1` archive and verify `0` errors, `0` warnings, `0` open questions, proper directory-vs-leaf `in_file: true` grammar, and zero lexical-purity violations.
3. **Strict Reference-Only Envelope & Raw RCG Audit Gate:** Unit tests and runtime execution verify `assert_reference_only_envelope` enforces `RCGReferenceEnvelope` (`sender_ref`/`sender_module`, `receiver_ref`/`receiver_module`, `target_ref`, `ref_ids`, `relation`/`intent`, optional `control_ref` -> `@rcg/ops/...`) across every inter-module and `M2` liaison handoff and fails loudly on any raw prose, code, test, traceback, or ad-hoc side-channel payload dict; inspect `stage_messages.json` / `stage_messages_transcript.md` and stage RCG snapshots directly to confirm `0` raw-payload leaks and honest conflict/structural-only reporting.
4. **`@rcg/self/mind/*` `MindsEye` Write-Back Gate:** Inspect `MindsEyeMetaLedger` and `@rcg/self/mind/*` entries directly to verify `rcg_git_mindseye_telemetry.py` writes deterministic commit-timeline progress, `ETA_MISCALIBRATION` vs. `EXECUTION_INEFFICIENCY` attribution, and structural upgrade deltas back into the RCG self-model.
