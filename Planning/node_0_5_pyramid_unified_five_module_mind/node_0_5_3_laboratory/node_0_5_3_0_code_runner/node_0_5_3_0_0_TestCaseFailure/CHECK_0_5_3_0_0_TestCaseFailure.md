---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.TestCaseFailure.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.TestCaseFailure

1. Verify `TestCaseFailure` is decorated with `@dataclass`, declares all 11 specified fields with isolated `default_factory` defaults on `args` and `kwargs`, and exposes `to_dict(self) -> Dict[str, Any]`.
2. Verify `to_dict()` preserves `expected`, `expected_exc`, `observed`, `observed_exc`, `args`, `kwargs`, and `traceback` across `AssertionError` and `ExpectedExceptionMissing` cases with `0` LLM calls.
