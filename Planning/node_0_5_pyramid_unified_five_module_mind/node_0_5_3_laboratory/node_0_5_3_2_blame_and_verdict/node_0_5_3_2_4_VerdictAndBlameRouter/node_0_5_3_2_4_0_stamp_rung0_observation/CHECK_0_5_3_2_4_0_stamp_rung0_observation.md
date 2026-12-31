---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.stamp_rung0_observation.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.stamp_rung0_observation

1. Verify `@rcg/lab/observation/<node_id>/r<round_idx>` is stamped into `TwoRCGBridge` / `ActiveRCGCircuit` with `direct_weight=1.00` for empirical `Rung 0` verdicts/refutations (distinct from advisory `M3A` `DIRECT=0.30`) and `direct_weight=0.50` for `structural_only`.
2. Verify `classify_structural_vs_behavioral_tier` and `compute_stepping_sine_continuum` run deterministically with `m4_llm_calls == 0`.
3. Verify empirical refutation (`passed=False`) triggers `StratifiedMaxSAT` (`revise_stratified_beliefs`) when Z3 is available and deterministic `host_continuum_fallback` when Z3 is unavailable, keeping `Rung 0` observations un-retracted.
4. Verify `ProposeGlobalUpdate` is persisted at `@rcg/lab/proposal/<node_id>/r<round_idx>` before `observation_ref` and `proposal_ref` are returned.
