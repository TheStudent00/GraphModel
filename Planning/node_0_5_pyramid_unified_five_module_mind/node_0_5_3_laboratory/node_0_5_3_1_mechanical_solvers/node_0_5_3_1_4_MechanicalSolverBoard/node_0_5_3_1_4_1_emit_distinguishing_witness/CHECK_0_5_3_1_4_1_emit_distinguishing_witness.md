---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.emit_distinguishing_witness.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.emit_distinguishing_witness

1. Verify `emit_distinguishing_witness` runs `AutoDataSynthesizer`, `probe_callable_against_witnesses`, and `verify_code_on_witness_pool` deterministically with `m4_llm_calls == 0` and `m3_calls == 0`.
2. Verify emitted payloads format `WITNESS_TABLE_JSON:` losslessly and commit every distinguishing witness as a sacred `Rung 0` node (`@rcg/lab/witness/<node_id>/<sha>`) with a typed `evidence_for` `RCGConnector` edge into `ActiveRCGCircuit` (`[0_5_0_2]`).
3. Verify the return value contains strictly `@rcg/lab/witness/...` URIs (zero raw-dict bypass) and raises `RuntimeError` if Write-Before-Send cannot commit to `self.circuit`.
