---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.simplify_compound_lines_on_escalation.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.simplify_compound_lines_on_escalation

1. Verify `simplify_compound_lines_on_escalation` returns `(code_str, False, [])` with `0` backend calls on clean Round-0 code (`round_idx=0`, `prior_failure_present=False`).
2. Verify activation on `round_idx >= 1` or dense nested one-liners rewrites ONLY compound lines into semantically named intermediate variables with zero `_step_k`/`_cond_k`/`_wcond_k` tokens.
3. Verify invalid or unbound-name-introducing rewrites safely revert to the original `code_str`.
