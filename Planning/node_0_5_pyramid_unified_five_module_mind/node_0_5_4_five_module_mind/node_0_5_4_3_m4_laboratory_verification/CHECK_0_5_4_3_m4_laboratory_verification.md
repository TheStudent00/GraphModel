---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification

1. **Strict Zero-LLM Enforcement:** Static AST inspection and runtime telemetry verify `m4_llm_calls == 0` across `m4_laboratory_verification.py` and all `[0_5_3_*]` laboratory modules.
2. **Sacred `Rung 0`, `StratifiedMaxSAT` & Anti-Rubber-Stamp Gate:** Verify `M4` stamps sacred `Rung 0` (`DIRECT=1.00`), updates `StratifiedMaxSAT` & falsification archives, blocks syntax-only checks from `>=0.85` behavioral certainty (`structural_only=True`, `<0.70`), preserves `CONFLICT_FLAGGED_M3B_VS_M3C`, and emits `blames_sub_node` edges.
3. **Strict Reference-Only `RCGReferenceEnvelope` Compliance Gate:** Verify every inbound `laboratory_liaison` dispatch and outbound `M4` verdict/blame response passes `assert_reference_only_envelope` after `O(1)` dereferencing and Write-Before-Send.
