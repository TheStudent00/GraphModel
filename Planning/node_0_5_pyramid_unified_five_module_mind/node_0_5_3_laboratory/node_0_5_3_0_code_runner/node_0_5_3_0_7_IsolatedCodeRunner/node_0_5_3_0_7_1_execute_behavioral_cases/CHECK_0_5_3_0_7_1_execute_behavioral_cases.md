---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.execute_behavioral_cases.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.execute_behavioral_cases

1. Verify `execute_behavioral_cases` executes in `python -I -B` (and via injected `run_probe_fn`), handles `TimeoutExpired` and missing `GENERAL_LAB_JSON:`, extracts `LeafWitness` rows, and sets `structural_only=False` iff `total_tests > 0`.
2. Verify `is_non_crashing_value_mismatch=True` when all failures are `AssertionError` / `ExpectedExceptionMissing`, and `llm_calls == 0`.
