---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule.verify_assembled_module.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule.verify_assembled_module

1. Verify `verify_assembled_module` executes with `m4_llm_calls == 0` (zero `m3c_author` or `backend.generate` calls inside `M4`) and validates inbound/outbound `RCGReferenceEnvelope`s.
2. Verify cross-node integration failures emit `blames_sub_node` edges pointing to implicated `sub_node`s and `ProposeGlobalUpdate` records in `[0_5_0]`.
3. Verify non-crashing `M3B`-vs-`M3C` mismatches set `passed=False` and preserve `CONFLICT_FLAGGED_M3B_VS_M3C` refs.
