---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.compile_rcg1_planplan_tree.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.compile_rcg1_planplan_tree

1. Verify every emitted node (including atomic leaves) produces a folder-backed `CORE`, `CHECK`, `PROGRESS`, and `DASHBOARD` with zero unfoldered leaf declarations.
2. Verify emitted `RCG 1` trees pass `plan.sh check --strict` and `plan.sh hygiene --strict` with `0` errors, `0` warnings, and `0` open questions.
3. Verify `PermissionError` triggers if `compile_rcg1_planplan_tree` targets the live repository `Planning/` root without `GRAPHMODEL_ALLOW_REAL_PLANNING_WRITE=1`.
