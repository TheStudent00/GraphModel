---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner

1. Verify `IsolatedCodeRunner(timeout_s=15.0)` keeps `llm_calls == 0` across all entrypoints and dereferences `@rcg/...` inputs via `TwoRCGBridge.dereference_rcg_refs`.
2. Verify all three method `sub_nodes` (`build_worked_example_tests`, `execute_behavioral_cases`, `verify_exception_and_component_fast`) uphold `structural_only` separation and isolated execution.
