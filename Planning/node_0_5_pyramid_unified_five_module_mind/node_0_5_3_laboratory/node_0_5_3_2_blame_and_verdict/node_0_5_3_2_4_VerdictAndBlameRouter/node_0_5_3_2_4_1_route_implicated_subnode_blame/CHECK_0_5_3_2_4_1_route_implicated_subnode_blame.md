---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.route_implicated_subnode_blame.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.route_implicated_subnode_blame

1. Verify culprit `sub_node` helpers receive `@rcg/lab/blame/<super_id>/<sub_id>` nodes and both `blames_sub_node` and `depends_on` `RCGConnector` edges inside `ActiveRCGCircuit` (`[0_5_0_2]`).
2. Verify exception classes (`exclude_exception_class_symbols`) and verified-shielded `sub_node`s (`prior.passed is True` and `certainty_u >= 0.99` or unmentioned in failure report) are never blamed.
3. Verify `is_non_crashing_value_mismatch=True` with `test_source == "m3c"` writes `@rcg/lab/conflict/<node_id>/<idx>` (`CONFLICT_FLAGGED_M3B_VS_M3C`) nodes and `conflicts_with` edges without deleting failing tests.
4. Verify returned `outbound_envelope` passes `assert_reference_only_envelope` (`[0_5_1_1]`) carrying strictly `@rcg/...` references with `m4_llm_calls == 0`.
