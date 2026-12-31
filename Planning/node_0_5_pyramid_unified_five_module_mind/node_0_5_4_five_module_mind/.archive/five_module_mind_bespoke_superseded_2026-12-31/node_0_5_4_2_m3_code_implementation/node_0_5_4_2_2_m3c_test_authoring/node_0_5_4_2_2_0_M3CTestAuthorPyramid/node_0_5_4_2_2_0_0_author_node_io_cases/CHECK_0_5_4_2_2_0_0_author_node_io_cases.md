---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid.author_node_io_cases.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid.author_node_io_cases

1. Verify `author_node_io_cases` calls `assert_reference_only_envelope` on entry and exit, dereferences via `TwoRCGBridge.dereference_rcg_refs` with `0` raw-dict bypass, and queries `ActiveRCGCircuit` (`received_context`, `attention_gain_v1`, `co-node` connectors) directly.
2. Verify behavioral `IO_CASES` are authored for both top-level entrypoints and behavioral helper `sub_node`s while pure exception classes and structural component wrappers are skipped cleanly.
3. Verify `M3B`-vs-`M3C` disagreements write explicit `CONFLICT_FLAGGED_M3B_VS_M3C` nodes and `m3b_vs_m3c_conflict` connectors to `[0_5_0]` prior to returning the outbound `RCGReferenceEnvelope`.
