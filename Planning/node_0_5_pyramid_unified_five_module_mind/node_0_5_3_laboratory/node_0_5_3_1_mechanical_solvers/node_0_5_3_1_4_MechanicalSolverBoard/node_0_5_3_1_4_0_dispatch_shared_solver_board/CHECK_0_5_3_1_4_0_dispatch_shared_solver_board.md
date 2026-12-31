---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.dispatch_shared_solver_board.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.dispatch_shared_solver_board

1. Verify `< 2` `seed_witnesses` returns an unsolved `MechanicalLeafSolveResult` immediately without launching `CyclicCoordinator`, and duplicate `WITNESS_TABLE_JSON:` SHAs in `tried_witness_shas` are skipped deterministically.
2. Verify `CyclicCoordinator` executes across `("eusolver", "sypet", "hoogle_plus", "frame_solver")` up to `max_cegis_rounds=4` within `timeout_s=30.0`, injecting at most `4` CEGIS counterexamples per round and issuing `m4_llm_calls == 0` / `m3_calls == 0`.
3. Verify `lower_exception_sentinels_to_raises` produces `lowered_code` cleanly with zero unconditional Round-0 `_step_k` rewriting, evaluates 7-axis certainty via `[0_5_0_3]`, and commits `CallableProfile`, `NegativeConstraint`, `TreeTrimmingRecord`, and `verified_body` onto `ActiveRCGCircuit` (`[0_5_0_2]`) prior to reply.
