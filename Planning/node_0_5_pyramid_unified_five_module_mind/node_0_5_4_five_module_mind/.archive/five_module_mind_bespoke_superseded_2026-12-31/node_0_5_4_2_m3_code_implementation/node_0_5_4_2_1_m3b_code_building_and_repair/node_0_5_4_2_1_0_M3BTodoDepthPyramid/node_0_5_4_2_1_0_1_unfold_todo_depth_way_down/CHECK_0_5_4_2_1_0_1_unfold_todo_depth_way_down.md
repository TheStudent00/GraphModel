---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.unfold_todo_depth_way_down.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.unfold_todo_depth_way_down

1. Verify Round-0 code produced by `unfold_todo_depth_way_down` contains zero `_step_k`, `_cond_k`, or `_wcond_k` artifacts and zero `from __future__ import annotations` pragmas.
2. Verify isolated `ToDo` slot unfolding resolves nested `ToDo` docstrings round-by-round via `splice_isolated_todo_slot` and triggers crystallization/delegation repair when stubs or bypassed `sub_nodes` occur.
3. Verify locked parameter signatures and flat return shapes are preserved deterministically.
