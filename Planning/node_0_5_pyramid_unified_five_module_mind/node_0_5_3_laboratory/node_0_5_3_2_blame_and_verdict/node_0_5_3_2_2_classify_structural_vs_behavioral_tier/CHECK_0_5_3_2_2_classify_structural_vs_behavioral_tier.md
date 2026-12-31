---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.classify_structural_vs_behavioral_tier.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.classify_structural_vs_behavioral_tier

1. Verify `passed=True` with `behavioral_cases_executed > 0` returns `certainty_tier="behavioral_proven"`, `structural_only=False`, `certainty_u >= 0.92`, and `direct_weight=1.00`, and returns `certainty_u=1.0` when `solver_proven=True` or `verified_shield_active=True`.
2. Verify `passed=True` with `behavioral_cases_executed == 0`, `solver_proven=False`, and `is_exception_class=False` (including when `u_cont=0.98`) returns `certainty_tier="structural_only"`, `structural_only=True`, `0.45 <= certainty_u <= 0.65` (strictly `< 0.70`), `direct_weight=0.50`, and `behavioral_verification_pending_at_super_node=True`.
3. Verify `passed=False` returns `certainty_tier="behavioral_failed"`, `structural_only=False`, `certainty_u <= 0.45`, `direct_weight=1.00`, and `needs_blame_and_revision=True` (even when `is_exception_class=True`).
4. Verify `passed=True` and `is_exception_class=True` returns `certainty_tier="exception_structural_pass"`, `structural_only=True`, `certainty_u=0.80`, and `exclude_from_repair_queue=True`.
5. Verify negative `behavioral_cases_executed` values are clamped safely to `0` and never promoted to `behavioral_proven`.
