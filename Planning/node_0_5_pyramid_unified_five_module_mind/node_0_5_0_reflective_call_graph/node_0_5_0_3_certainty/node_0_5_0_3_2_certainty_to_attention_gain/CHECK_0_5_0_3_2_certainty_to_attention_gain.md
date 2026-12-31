---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.certainty_to_attention_gain.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.certainty_to_attention_gain

1. **Tier Separation & Log-Gain Signs:** Assert `gain >= 2.45` (`log_gain > 0.89`) for `LOCKED_SPEC_AXIOM` + `CONSTRUCTIVE_PRESCRIPTION`, `gain >= 1.95` for `PROVEN_OBSERVATION`, `gain <= 0.48` (`log_gain < -0.73`) for `M3A` `UNVERIFIED_HYPOTHESIS`, `gain <= 0.32` for `LOCAL_CONTRACT_OVERRIDDEN`, and `gain <= 0.55` for `STALE_UPSTREAM_CONTRACT_CHANGED`.
2. **Falsified/Refuted Clamp Gate:** Pass `falsified=True` and `refuted_prior=True` even with `certainty_f=0.99`; assert returned `log_gain <= 0.0` and `gain <= 1.0` strictly, and verify `4D` mask `compute_4d_log_gain_mask_values` places `<= 0.0` on falsified spans.
