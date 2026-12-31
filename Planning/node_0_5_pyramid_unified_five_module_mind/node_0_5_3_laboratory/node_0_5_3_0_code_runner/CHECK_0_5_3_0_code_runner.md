---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner

1. **Zero-LLM Runner Gate:** Static AST and runtime checks confirm `code_runner.py` issues `0` `generate()` or `mix_batch()` calls (`m4_llm_calls == 0`).
2. **Structural vs Behavioral Separation Gate:** Unit tests verify `run_structural_gates`, `run_oop_safety_gate`, `check_composer_ast_delegation`, and `verify_exception_and_component_fast` never set `structural_only=False` when zero behavioral tests execute.
3. **Isolated Execution & Witness Gate:** Integration tests confirm `build_isolated_runner_script`, `execute_behavioral_cases`, and `capture_execution_traceback` run `M3C` `IO_CASES` / `unittest` and `M1` worked examples in `python -I -B`, emit `GENERAL_LAB_JSON:` + `WITNESS_TABLE_JSON:`, isolate offending non-test symbols, and preserve non-crashing `AssertionError` conflict signals.
