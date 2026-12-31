---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.verify_exception_and_component_fast.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.verify_exception_and_component_fast

1. Verify exception fast gate confirms `issubclass(..., BaseException)` and `obj("probe")` instantiation, and component fast gate verifies `ast.ClassDef` + `run_oop_safety_gate`.
2. Verify both branches always set `structural_only=True` and `llm_calls == 0` when zero behavioral `IO_CASES` ran.
