---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.build_isolated_runner_script.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.build_isolated_runner_script

1. Verify generated scripts parse cleanly (`ast.parse`), hoist `from __future__ import ...` lines, preserve `bool` vs `int`, `tuple`, `set`, `NaN`/`Inf`, and exception sentinels, and emit single-line `GENERAL_LAB_JSON:` + `WITNESS_TABLE_JSON:`.
2. Verify optional `oop_owner_class` and `oop_method_name` parameters fed from the ratified `PlanPlan` node bind explicitly to the declared owning class (resolving shared method names across classes and prefix-stripped method names), support `owner_class`/`init_args`/`init_kwargs` stateful class instantiation in `IO_CASES`, and retain `_SelfProxy` scoped to `oop_owner_class` strictly as a stateless fallback (including `co-node` `self.<helper>(...)` delegation) without `TypeError`.
3. Verify `_invoke_case_fn` wraps only `inspect.signature` in `try/except` so legitimate exceptions raised by OOP methods propagate untouched to `expected_exc` handling, and witness `inputs` label zipping skips auto-bound `self`/`cls` when `args` omits `self`.
4. Verify zero host-state mutation and `0` LLM calls during synthesis and isolated execution.
