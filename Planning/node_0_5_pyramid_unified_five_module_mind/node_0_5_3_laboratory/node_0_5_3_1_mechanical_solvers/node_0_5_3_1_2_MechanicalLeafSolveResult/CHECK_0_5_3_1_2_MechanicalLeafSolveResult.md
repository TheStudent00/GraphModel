---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalLeafSolveResult.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalLeafSolveResult

1. Verify `MechanicalLeafSolveResult` includes `solved`, `fn_name`, `winning_solver`, `raw_solver_code`, `lowered_code`, `m3_calls == 0`, `m4_llm_calls == 0`, `seed_passed`, `seed_total`, `pool_passed`, `pool_total`, `cegis_rounds`, `elapsed_s`, `certainty`, `structured_witness_report`, `handoff_events_count`, `tree_trimming_history`, and `witness_rcg_refs`.
2. Verify `lowered_code` applies `lower_exception_sentinels_to_raises` cleanly and performs zero unconditional Round-0 `atomic_line_normalizer` (`_step_k`) rewriting.
3. Verify `solved` is `True` only when `seed_passed == seed_total > 0` and `pool_passed == pool_total > 0`, and every entry in `witness_rcg_refs` begins with `@rcg/`.
