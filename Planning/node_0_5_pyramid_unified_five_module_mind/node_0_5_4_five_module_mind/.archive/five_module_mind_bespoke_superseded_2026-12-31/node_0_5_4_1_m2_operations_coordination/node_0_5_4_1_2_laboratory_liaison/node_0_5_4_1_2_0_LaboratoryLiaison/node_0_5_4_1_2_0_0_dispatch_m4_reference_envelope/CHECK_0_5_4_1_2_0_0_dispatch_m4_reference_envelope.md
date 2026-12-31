---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.laboratory_liaison.LaboratoryLiaison.dispatch_m4_reference_envelope.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.laboratory_liaison.LaboratoryLiaison.dispatch_m4_reference_envelope

1. Dispatches a valid `RCGReferenceEnvelope` (`relation='submits_for_verification'`, `intent='verify_node'`) carrying candidate, `M3C` test, and `M1` `@rcg/input_analysis/data/*` URIs.
2. Rejects any `lab_executor` return value that embeds raw tracebacks or code strings via `assert_reference_only_envelope`.
3. Extracts returned `@rcg/...` `verdict_ref` and `blame_refs` with `local_depth_used == 0`.
