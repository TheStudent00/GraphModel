---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.build_worked_example_tests.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.build_worked_example_tests

1. Verify `build_worked_example_tests` returns `""` for empty inputs and exception-class nodes, and valid `ast.parse`-able `IO_CASES = [...]` for normal positive and `__RCG_RAISE__:` sentinel worked examples.
2. Verify `0` LLM calls are issued (`m4_llm_calls == 0`).
