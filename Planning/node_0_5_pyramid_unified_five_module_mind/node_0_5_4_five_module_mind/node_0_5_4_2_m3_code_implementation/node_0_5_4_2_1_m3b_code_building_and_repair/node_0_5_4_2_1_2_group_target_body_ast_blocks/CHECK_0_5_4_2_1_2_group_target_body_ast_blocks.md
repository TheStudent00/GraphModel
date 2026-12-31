---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.group_target_body_ast_blocks.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.group_target_body_ast_blocks

1. Verify `group_target_body_ast_blocks` excludes verified preamble classes/imports/docstrings and covers `100%` of executable lines in the target callable's AST body.
2. Verify consecutive simple statements coalesce cleanly up to `max_simple_group_lines` while compound `if`/`for`/`while`/`try` blocks remain distinct.
3. Verify `SyntaxError` fallback still returns contiguous non-empty blocks covering the callable range.
