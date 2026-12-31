---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.build_isolated_runner_script
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: build_isolated_runner_script
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_5_build_isolated_runner_script/CORE_0_5_3_0_5_build_isolated_runner_script.md
super_node:
    name: code_runner
    path: ../CORE_0_5_3_0_code_runner.md
sub_nodes: []
---

# CORE 0_5_3_0_5 — build_isolated_runner_script

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.build_isolated_runner_script
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [code_runner](../CORE_0_5_3_0_code_runner.md)

## sub_nodes

*(none yet)*

## definition

Zero-LLM deterministic Python subprocess script generator (`m4_llm_calls == 0`). Synthesizes a self-contained, host-isolated runner script combining hoisted `from __future__ import ...` statements, candidate implementation source, `M3C` `IO_CASES` / `test_*` / `unittest.TestCase` suites, and `M1` `@rcg/input_analysis/data/*` worked-example cases. Embeds lossless typed JSON encoding/decoding (distinguishing `bool` vs `int`, `tuple`, `set`, `dict`, `float`, `NaN`/`Inf`, and exception sentinels), captures per-case witness rows, and emits single-line `GENERAL_LAB_JSON:` plus `WITNESS_TABLE_JSON:` markers with zero host-state mutation.

## rcg_reads_and_writes

- **Reads:** Takes `candidate_code`, `test_code` (authored by `M3C` or lowered from `@rcg/input_analysis/data/*` worked examples), and `target_symbols`.
- **Writes:** Produces the self-contained script string executed by `IsolatedCodeRunner.execute_behavioral_cases` (`[0_5_3_0_7_1]`), whose stdout emits `GENERAL_LAB_JSON:` and `WITNESS_TABLE_JSON:` payloads for `capture_execution_traceback` (`[0_5_3_0_6]`) and `mechanical_solvers` (`[0_5_3_1]`).

## algorithm_and_logic

1. Apply future-import hoisting to `candidate_code` and `test_code` (`from __future__ import ...` moved to top without duplicates) and serialize `{"candidate_code", "test_code", "target_symbols"}` via double-escaped `json.dumps` into `PAYLOAD`.
2. Emit deterministic helpers inside the script:
   - `_strict_eq(a, b, tol=1e-6)`: separates `bool` from `int`, treats `NaN == NaN`, compares `Inf` exactly, compares floats within `tol`, and recurses over `list`, `tuple`, `set`, and `dict`.
   - `_enc(val)`: tags `bool`, `int`, `float`, `float_str` (`NaN`/`Inf`), `tuple`, `set`, `dict`, and fallback `repr` into lossless typed JSON objects (`__t__`).
   - `_norm_exc_name(raw_exc)`: normalizes exception classes, instances, strings, and `__RCG_RAISE__:Exc:tag` sentinels into exception class names.
3. `exec` `CAND_CODE` into `ns = {"__name__": "candidate_module"}`; on exception emit `GENERAL_LAB_JSON:` with `stage_reached="candidate_exec"`. Verify every symbol in `TARGET_SYMS` exists at top-level or as a method on a defined class in `ns` and is a `BaseException` subclass (for `*Error`/`*Exception`) or `callable`; otherwise emit `stage_reached="symbol_check"`.
4. Parse `TEST_CODE` AST to detect `IO_CASES`, `test_*` functions, `unittest.TestCase` classes, and top-level `assert` statements; execute `IO_CASES` (deduplicating `(fn_name, repr(args), repr(kwargs))`, and automatically binding a lightweight `_SelfProxy(ns)` — or instantiated owning component class when defined in `ns` — for Wave-1 `oop_role == "method"` functions whose first positional parameter is `self` and whose `IO_CASES` omit `self`, while also resolving sibling `self.<helper>(...)` calls in `ns`), `test_*` functions (injecting `SimpleNamespace(**ns)` if 1 positional arg), and `unittest.TestCase` suites.
5. Extract `io_witness_rows` from `IO_CASES` and literal `assert fn(lit_args) == lit_exp` statements containing `(fn_name, args, kwargs, expected, expected_exc, observed, observed_exc, passed, origin)`, print single-line `WITNESS_TABLE_JSON:` (when witness rows exist) and single-line `GENERAL_LAB_JSON:` at exit.

## edge_cases_and_invariants

1. **NaN / Inf / Bool-vs-Int Precision:** `True` never matches `1`, `False` never matches `0`, and `float("nan")` / `float("inf")` round-trip cleanly via `"float_str"`.
2. **OOP `self`-Method Isolation Binding:** Wave-1 methods (`def m(self, ...)`) executed before their `oop_owner_class` is assembled receive a `_SelfProxy(ns)` when `IO_CASES` pass logical arguments without `self`, and any `self.<sibling>(...)` call binds to sibling `self`-taking functions in `ns` without crashing with `TypeError: missing 1 required positional argument`.
3. **Zero Host Mutation:** Script runs strictly in memory inside a temporary working directory under `python -I -B` without importing or writing host `GraphModel` state.
4. **Zero-LLM Construction:** Deterministic template assembly (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Receives worked-example `IO_CASES` from `build_worked_example_tests` (`[0_5_3_0_7_0]`) or `M3C` test suites (`[0_5_4_2_2]`).
- **Co-Nodes:** Output JSON markers are parsed by `capture_execution_traceback` (`[0_5_3_0_6]`) and `execute_behavioral_cases` (`[0_5_3_0_7_1]`).
- **Downstream Dependents:** `WITNESS_TABLE_JSON:` rows feed `mechanical_solvers` (`[0_5_3_1]`).

## design

```yaml
inputs:
  - name: candidate_code
    type: str
    kind: positional_or_keyword
    description: "Candidate Python implementation code to execute in isolation."
  - name: test_code
    type: str
    kind: positional_or_keyword
    description: "M3C test suite or worked-example IO_CASES test source."
  - name: target_symbols
    type: "Sequence[str]"
    kind: positional_or_keyword
    description: "Ordered target symbol names expected in candidate_code."
outputs:
  name: runner_script
  type: str
  description: "Self-contained Python runner script printing single-line GENERAL_LAB_JSON: and WITNESS_TABLE_JSON: markers."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.execute_behavioral_cases
    name: execute_behavioral_cases
    contract: "BehavioralVerificationResult"
    description: "Runs the generated runner_script inside python -I -B or run_probe_fn."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.capture_execution_traceback
    name: capture_execution_traceback
    contract: "Tuple[List[TestCaseFailure], List[str], str]"
    description: "Parses GENERAL_LAB_JSON: and tracebacks emitted by the runner script."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`build_isolated_runner_script`).
