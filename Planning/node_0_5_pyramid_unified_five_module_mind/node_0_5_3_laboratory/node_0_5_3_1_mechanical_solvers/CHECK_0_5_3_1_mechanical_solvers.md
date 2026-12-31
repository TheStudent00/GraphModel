---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers

1. **Zero-LLM Solver Board Gate:** Verify `extract_worked_examples_for_board`, `dispatch_shared_solver_board`, and `emit_distinguishing_witness` enforce `m4_llm_calls == 0` and `m3_calls == 0` across both in-process and Cloud Tower (`tower-submit`) runs.
2. **Typed Witness & Hole Contract Gate:** Verify `LeafWitness` preserves strict `bool`-vs-`int`, `NaN`/`Inf`, `tuple`, `dict`, and `__RCG_RAISE__:` exception sentinel semantics across typed JSON round-trips, and `BranchHoleSpec` binds `@rcg/...` context and `>= 2` seed/pool witnesses deterministically.
3. **Clean Lowering (No `_step_k` Rewrite) Gate:** Verify `MechanicalLeafSolveResult.lowered_code` is produced solely by `lower_exception_sentinels_to_raises` with zero unconditional Round-0 `atomic_line_normalizer` (`_step_k`) rewriting.
4. **CEGIS, Certainty & Write-Before-Send Gate:** Verify `dispatch_shared_solver_board` enforces the `>= 2` worked-example gate and SHA deduplication, runs `eusolver`/`sypet`/`hoogle_plus`/`frame_solver` with CEGIS counterexamples (`<= 4` per round), scores 7-axis certainty via `[0_5_0_3]`, commits `CallableProfile`/`NegativeConstraint`/`TreeTrimmingRecord` to `[0_5_0_2]`, and `emit_distinguishing_witness` commits sacred `Rung 0` `@rcg/lab/witness/...` nodes with `evidence_for` edges before returning strictly `@rcg/...` refs.
