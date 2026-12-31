---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard

1. Verify `MechanicalSolverBoard` wraps `AutoDataSynthesizer`, `SharedSolverBoard`, and `CyclicCoordinator` over `("eusolver", "sypet", "hoogle_plus", "frame_solver")` with `m4_llm_calls == 0` and `m3_calls == 0`.
2. Verify both in-process execution (`use_tower=False`) and Cloud Tower offloading (`use_tower=True` via `tower-submit`) synchronize discovered `CallableProfile`, `NegativeConstraint`, `TreeTrimmingRecord`, and sacred `Rung 0` witnesses onto `ActiveRCGCircuit` (`[0_5_0_2]`).
3. Verify `dispatch_shared_solver_board` and `emit_distinguishing_witness` enforce SHA deduplication (`tried_witness_shas`) and Write-Before-Send `@rcg/...` integrity.
