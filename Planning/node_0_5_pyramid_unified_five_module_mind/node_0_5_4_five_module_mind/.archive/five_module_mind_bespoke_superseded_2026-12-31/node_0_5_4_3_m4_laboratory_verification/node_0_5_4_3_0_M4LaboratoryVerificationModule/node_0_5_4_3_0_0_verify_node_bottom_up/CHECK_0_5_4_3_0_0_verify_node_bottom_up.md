---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule.verify_node_bottom_up.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule.verify_node_bottom_up

1. Verify `verify_node_bottom_up` executes with `m4_llm_calls == 0`, calls `assert_reference_only_envelope` + `dereference_rcg_refs`, and stamps sacred `Rung 0` (`DIRECT=1.00`) on empirical pass.
2. Verify untested behavioral helpers receive `structural_only=True` with `certainty_u < 0.70` rather than `>= 0.85` rubber-stamping.
3. Verify failures execute `StratifiedMaxSAT` belief revision, archive falsification traces, preserve `CONFLICT_FLAGGED_M3B_VS_M3C`, and write `blames_sub_node` edges before returning an `RCGReferenceEnvelope`.
4. Verify single-source `@rcg/code/deps/*` resolution and AST top-level symbol deduplication prevent synthetic `Duplicate top-level definition` failures across multi-wave verification (even when legacy `assembled_deps_code` and `@rcg/code/deps/*` both appear).
5. Verify `verify_node_bottom_up` does NOT call retired Round-0 `normalize_to_atomic_lines` and preserves clean Round-0 idiomatic Python verbatim (`0` injected `_step_k` / `_cond_k` temporaries).
