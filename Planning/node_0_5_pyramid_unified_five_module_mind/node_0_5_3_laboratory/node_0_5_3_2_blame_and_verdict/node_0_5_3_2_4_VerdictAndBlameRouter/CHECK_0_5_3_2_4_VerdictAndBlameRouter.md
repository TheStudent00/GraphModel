---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter

1. Verify `VerdictAndBlameRouter` maintains `m4_llm_calls == 0` across both `stamp_rung0_observation` and `route_implicated_subnode_blame`.
2. Verify Write-Before-Send: every `@rcg/lab/observation/*`, `@rcg/lab/proposal/*`, `@rcg/lab/blame/*`, and `@rcg/lab/conflict/*` ref returned in `RCGReferenceEnvelope` exists in `ActiveRCGCircuit` before envelope emission.
3. Verify outbound envelopes pass `assert_reference_only_envelope` (`[0_5_1_1]`) with zero raw source code, test code, or traceback payloads embedded.
4. Verify fallback resolution when `circuit` or `connector_registry` is omitted resolves cleanly from `bridge` without dropping `Rung 0` or blame persistence.
