---
id: graph_model.pyramid_unified_five_module_mind.m5_delivery_and_logistics.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.m5_delivery_and_logistics

1. **Zero-LLM Enforcement:** Verify `m5_llm_calls == 0` across `m5_delivery_report.py` and `mind_logistics.py` via static AST and runtime checks.
2. **Strict PlanPlan RCG 1 Compliance:** Run `plan.sh check --strict` and `plan.sh hygiene --strict` on every live emitted RCG 1 tree and verify `0` errors, `0` warnings, `0` open questions, proper directory-vs-leaf `in_file: true` grammar, and zero lexical-purity violations.
3. **Transcript & Telemetry Integrity:** Inspect `stage_messages_transcript.md` and `MindsEyeMetaLedger` outputs directly to verify complete inter-module envelope logging, honest surfacing of unresolved conflicts or structural-only caveats, and deterministic commit/ETA attribution.
