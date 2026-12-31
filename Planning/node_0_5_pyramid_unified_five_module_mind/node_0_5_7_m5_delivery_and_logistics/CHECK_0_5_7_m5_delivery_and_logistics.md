---
id: graph_model.pyramid_unified_five_module_mind.m5_delivery_and_logistics.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.m5_delivery_and_logistics

1. **Zero-LLM Settled-RCG Compilation Gate:** Verify `m5_llm_calls == 0` across `m5_delivery_report.py`, `mind_logistics.py`, and `planplan_rcg1_compiler.py` via static AST and runtime checks, confirming the final assembled program is compiled deterministically from the settled Active RCG.
2. **Strict `0/0` PlanPlan RCG 1 Archive Gate:** Run `plan.sh check --strict` and `plan.sh hygiene --strict` on every live emitted `PlanPlan` `RCG 1` archive and verify `0` errors, `0` warnings, `0` open questions, proper directory-vs-leaf `in_file: true` grammar, and zero lexical-purity violations.
3. **Per-Stage Raw RCG & Artifact Audit Gate:** Verify raw intermediate RCG snapshots and module outputs are audited at every stage (`M1..M5`), and inspect `stage_messages.json` / `stage_messages_transcript.md` directly to confirm `mind_logistics.py` transports typed RCG handles/envelopes cleanly without bypassing the RCG or hiding unresolved conflicts or structural-only caveats.
4. **`@rcg/self/mind/*` `MindsEye` Write-Back Gate:** Inspect `MindsEyeMetaLedger` and `@rcg/self/mind/*` entries directly to verify `rcg_git_mindseye_telemetry.py` writes deterministic commit-timeline progress, `ETA_MISCALIBRATION` vs. `EXECUTION_INEFFICIENCY` attribution, and structural upgrade deltas back into the RCG self-model.
