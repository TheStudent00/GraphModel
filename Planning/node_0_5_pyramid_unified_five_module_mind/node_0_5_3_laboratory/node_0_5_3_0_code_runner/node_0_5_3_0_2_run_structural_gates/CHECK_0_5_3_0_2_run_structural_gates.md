---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_structural_gates.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_structural_gates

1. Verify `run_structural_gates` rejects syntax errors, unbound names, stub bodies (`pass`, `...`, `raise NotImplementedError`), arity mismatches, OOP self-call defects, and un-delegated composers with `ok=False` and specific `stage_tag`.
2. Verify passing all structural checks returns `(True, "STRUCTURAL_OOP_PASS", [])` with `0` LLM calls and never marks `structural_only=False`.
