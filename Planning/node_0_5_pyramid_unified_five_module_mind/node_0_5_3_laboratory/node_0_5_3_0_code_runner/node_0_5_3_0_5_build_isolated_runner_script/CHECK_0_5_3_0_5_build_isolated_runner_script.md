---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.build_isolated_runner_script.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.build_isolated_runner_script

1. Verify generated scripts parse cleanly (`ast.parse`), hoist `from __future__ import ...` lines, preserve `bool` vs `int`, `tuple`, `set`, `NaN`/`Inf`, and exception sentinels, and emit single-line `GENERAL_LAB_JSON:` + `WITNESS_TABLE_JSON:`.
2. Verify Wave-1 `oop_role == "method"` functions (`def m(self, ...)`) invoked via `IO_CASES` without `self` bind `_SelfProxy(ns)` cleanly (including sibling `self.<helper>(...)` delegation) without `TypeError`.
3. Verify zero host-state mutation and `0` LLM calls during synthesis and isolated execution.
