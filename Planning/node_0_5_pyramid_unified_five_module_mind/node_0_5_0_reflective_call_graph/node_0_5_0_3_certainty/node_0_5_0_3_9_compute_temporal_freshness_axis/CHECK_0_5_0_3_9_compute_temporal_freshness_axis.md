---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_temporal_freshness_axis.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_temporal_freshness_axis

1. **Fresh vs. Unmutated Prior vs. Stale Contract:** Assert `(0.32, "STALE_UPSTREAM_CONTRACT_CHANGED")` when `verified_commit_sha="sha1"`, `current_commit_sha="sha2"`, and `contract_mutated_since_verify=True` (with `attention_gain <= 0.55` and `"needs_reevaluation"` in directive); assert `(0.78, "PRIOR_COMMIT_UNMUTATED")` for `sha1 != sha2` without mutation; and `(1.00, "FRESH_CURRENT_EPOCH")` when `sha2 == sha2`.
