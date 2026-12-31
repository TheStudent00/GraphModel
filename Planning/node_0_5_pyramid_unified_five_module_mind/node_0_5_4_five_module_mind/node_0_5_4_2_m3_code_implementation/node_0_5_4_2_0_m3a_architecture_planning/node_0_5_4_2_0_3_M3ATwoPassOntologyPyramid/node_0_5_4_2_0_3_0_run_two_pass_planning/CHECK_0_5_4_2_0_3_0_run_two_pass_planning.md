---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid.run_two_pass_planning.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid.run_two_pass_planning

1. Verify `run_two_pass_planning` rejects raw non-reference envelopes via `assert_reference_only_envelope` and resolves `M1` + `received_context` + `attention_gain_v1` in `O(1)` via `TwoRCGBridge.dereference_rcg_refs`.
2. Verify Write-Before-Send: settled nodes, `RCGConnector` edges, and bottom-up waves exist in `[0_5_0]` before the outbound `RCGReferenceEnvelope` is constructed.
3. Verify emitted `PlanPlan` files use folder-backed `CORE`/`CHECK`/`PROGRESS.md` nodes exclusively under the active ban.
