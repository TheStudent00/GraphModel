---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_oop_safety_gate.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_oop_safety_gate

1. Verify `run_oop_safety_gate` catches duplicate top-level definitions, unresolved `self.<method>()` calls, and calls to `forbidden_super_nodes` while allowing `_KNOWN_SAFE_BASES` and `allowed_self_methods`.
2. Verify `skip_class_names`, `target_method_name`, and `__getattr__` lineage exemptions behave deterministically with `0` LLM calls.
