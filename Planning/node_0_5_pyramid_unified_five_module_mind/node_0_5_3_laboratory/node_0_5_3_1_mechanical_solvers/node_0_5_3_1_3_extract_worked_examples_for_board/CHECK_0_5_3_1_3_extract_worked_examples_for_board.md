---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.extract_worked_examples_for_board.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.extract_worked_examples_for_board

1. Verify `extract_worked_examples_for_board` safely extracts `(inputs -> expected / expected_exc)` witnesses from `M3C` `IO_CASES`, `M1` `@rcg/input_analysis/data/*` records, and `WITNESS_TABLE_JSON:` reports without executing arbitrary code (`_safe_eval_ast_with_env` only, `m4_llm_calls == 0`).
2. Verify signature parameter binding merges positional args, keyword args, and signature defaults, deduplicates by canonical input key, and respects `max_per_symbol = 24`.
3. Verify symbols with `< 2` worked examples are blocked by the `>= 2` worked-example dispatch gate before solver board launch.
