---
id: graph_model.pyramid_unified_five_module_mind.per_node_lab_verifier.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.per_node_lab_verifier

1. **Strict Zero-LLM Enforcement:** Static AST inspection and runtime telemetry verify `m4_llm_calls == 0` across both `per_node_lab_verifier.py` and `general_lab_verifier.py`.
2. **Anti-Rubber-Stamp Verdict Inspection:** Inspect raw `M4` verification envelopes to verify that no behavioral helper `sub_node` receives behavioral-pass certainty (`>=0.85`) without executed behavioral test cases, and that syntax-only passes carry an explicit `structural_only` flag in a lower certainty band.
3. **Sacred `Rung 0` & Blame Routing:** Verify `StratifiedMaxSAT` preserves sacred `Rung 0` empirical witnesses separately from advisory `M3A` diagnoses, surfaces `CONFLICT_FLAGGED_M3B_VS_M3C` honestly, and routes `sub_node`-implicated caller failures directly to repair and re-verify the blamed `sub_node`.
