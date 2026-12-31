---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.sanitize_generated_code.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.sanitize_generated_code

1. Verify `sanitize_generated_code` strips ```python fences, `# INSTRUCTION:` echo lines, and `from __future__ import annotations` pragmas.
2. Verify redefined dependency functions/classes in `forbidden_defs` (including their decorators) are pruned without harming `target_name`.
3. Verify drifted parameter headers are restored to `locked_signature` and `ast_valid` accurately reflects `ast.parse`.
