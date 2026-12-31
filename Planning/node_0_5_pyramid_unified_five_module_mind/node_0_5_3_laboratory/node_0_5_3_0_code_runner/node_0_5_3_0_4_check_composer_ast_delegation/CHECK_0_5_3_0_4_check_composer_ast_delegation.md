---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.check_composer_ast_delegation.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.check_composer_ast_delegation

1. Verify non-leaf composer functions that omit calls to verified direct `sub_node`s or return bare constants receive a non-`None` diagnostic naming the bypassed `sub_node`.
2. Verify `in_file=True` leaves, exception classes, and composers invoking non-transitive stage workers return `None` with `0` LLM calls.
