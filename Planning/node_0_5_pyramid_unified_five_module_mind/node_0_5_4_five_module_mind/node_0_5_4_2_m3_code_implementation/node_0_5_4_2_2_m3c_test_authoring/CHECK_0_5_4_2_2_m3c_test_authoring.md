---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring

1. **Central Active `RCG` Hub Dereference & Write-Before-Send Gate (Zero Bypass):** Verify `M3C` dereferences `@rcg/...` refs via `TwoRCGBridge.dereference_rcg_refs`, queries `ActiveRCGCircuit` + `circuit.received_context` + `attention_gain_v1` directly (`0` raw-dict bypass), and writes `IO_CASES` nodes plus `CONFLICT_FLAGGED_M3B_VS_M3C` nodes/edges into `[0_5_0]` without auto-dropping failing tests.
2. **Node Scoping & Helper Coverage:** Verify `M3C` scopes each single-node pass to that node's logical spec handle(s) plus `M1` apex and emits executable `IO_CASES` for both top-level entrypoints and behavioral helper `sub_node`s.
3. **Raw `IO_CASES` Spec-Fidelity Inspection:** Inspect raw generated `IO_CASES` directly against the task specification to confirm accurate expected outputs, preserved compound tokens/identifiers, edge-case and error-class coverage, zero duplicates, and zero hallucinated expectations.
4. **Prompt Canon & Conflict Preservation:** Verify `0` internal jargon and `0` prohibited directive words across all `M3C` prompts (`V6`/`B3`/`E4b`) and confirm `M3B`-vs-`M3C` disagreements are preserved as typed Active `RCG` conflict nodes/edges.
5. **Strict Reference-Only `RCGReferenceEnvelope` Compliance Gate:** Verify every inbound `implementation_liaison` dispatch and outbound `M3C` reply passes `assert_reference_only_envelope`.
