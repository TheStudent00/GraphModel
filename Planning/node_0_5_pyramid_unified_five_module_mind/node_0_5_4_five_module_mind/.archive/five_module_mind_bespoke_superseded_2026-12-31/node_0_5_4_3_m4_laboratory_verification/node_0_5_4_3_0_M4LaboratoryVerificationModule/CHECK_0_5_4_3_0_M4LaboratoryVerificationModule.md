---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule

1. AST scan confirms `M4LaboratoryVerificationModule` never imports or invokes `backend.generate` or `backend.mix_batch` (`m4_llm_calls == 0`).
2. Verify oversized non-exception nodes exceeding `max_isolated_lines + 15` raise `ValueError` rather than silently running monolithic verification.
3. Verify `ProposeGlobalUpdate` packets emit `source_module='laboratory'` and `target_aor='rcg_global'` without direct writes to `M3A`/`M3B` state.
