---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: IsolatedCodeRunner
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_7_IsolatedCodeRunner/CORE_0_5_3_0_7_IsolatedCodeRunner.md
super_node:
    name: code_runner
    path: ../CORE_0_5_3_0_code_runner.md
sub_nodes:
    - name: build_worked_example_tests
      path: node_0_5_3_0_7_0_build_worked_example_tests/CORE_0_5_3_0_7_0_build_worked_example_tests.md
    - name: execute_behavioral_cases
      path: node_0_5_3_0_7_1_execute_behavioral_cases/CORE_0_5_3_0_7_1_execute_behavioral_cases.md
    - name: verify_exception_and_component_fast
      path: node_0_5_3_0_7_2_verify_exception_and_component_fast/CORE_0_5_3_0_7_2_verify_exception_and_component_fast.md
---

# CORE 0_5_3_0_7 — IsolatedCodeRunner

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [code_runner](../CORE_0_5_3_0_code_runner.md)

## sub_nodes

- [build_worked_example_tests](node_0_5_3_0_7_0_build_worked_example_tests/CORE_0_5_3_0_7_0_build_worked_example_tests.md) — Deterministic zero-LLM method on `IsolatedCodeRunner` (`m4_llm_calls == 0`) that lowers `M1` `@rcg/input_analysis/data/*` worked-example records into valid Python `IO_CASES = [...]` test source for `build_isolated_runner_script` (`[0_5_3_0_5]`).
- [execute_behavioral_cases](node_0_5_3_0_7_1_execute_behavioral_cases/CORE_0_5_3_0_7_1_execute_behavioral_cases.md) — Zero-LLM isolated execution method on `IsolatedCodeRunner` (`m4_llm_calls == 0`).
- [verify_exception_and_component_fast](node_0_5_3_0_7_2_verify_exception_and_component_fast/CORE_0_5_3_0_7_2_verify_exception_and_component_fast.md) — Deterministic zero-LLM fast structural verification method on `IsolatedCodeRunner` (`m4_llm_calls == 0`) handling two non-behavioral node classes: (1) custom exception declarations (AST parse, isolated compile/exec, `issubclass(..., BaseException)` check, and `obj("probe")` instantiation check) and (2) `oop_role == "component_class"` data/container classes (`ast.ClassDef` presence check, stub-container merging against `deps_code`, and `run_oop_safety_gate`).

## definition

Zero-LLM isolated execution engine (`timeout_s: float = 15.0`, `llm_calls: int = 0`) implementing `GeneralLabVerifier` semantics inside `code_runner` (`[0_5_3_0]`). Dereferences candidate code refs, `M3C` `IO_CASES`, and `M1` `@rcg/input_analysis/data/*` worked-example artifacts in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`), enforces `run_structural_gates` (`[0_5_3_0_2]`) before any execution, and dispatches either `verify_exception_and_component_fast` (`[0_5_3_0_7_2]`) or `build_worked_example_tests` (`[0_5_3_0_7_0]`) + `execute_behavioral_cases` (`[0_5_3_0_7_1]`).

## rcg_reads_and_writes

- **Reads via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`):** Resolves `@rcg/code/*`, `@rcg/tests/*`, `@rcg/input_analysis/data/*`, and `@rcg/node/*` references in `O(1)` in memory without GPU or LLM calls.
- **Writes to `ActiveRCGCircuit` (`[0_5_0_2]`):** Stores `@rcg/lab/trace/<node_id>` empirical trace artifacts and `BehavioralVerificationResult` (`[0_5_3_0_1]`) payloads prior to handoff to `blame_and_verdict` (`[0_5_3_2]`).

## algorithm_and_logic

1. Initialize with `timeout_s: float = 15.0`, `bridge: Optional[TwoRCGBridge] = None`, `llm_calls: int = 0`, and `_test_cache: Dict[str, str] = {}`.
2. On verification entry (`verify_node` / `verify_module`), dereference any `@rcg/...` code, test, or worked-example reference via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`).
3. Run `run_structural_gates` (`[0_5_3_0_2]`). On failure return `BehavioralVerificationResult(passed=False, structural_ok=False, structural_only=True, llm_calls=0, ...)`.
4. If the target is an exception or `component_class` node with no `M3C` test suite, delegate to `verify_exception_and_component_fast` (`[0_5_3_0_7_2]`) with `structural_only=True`.
5. Otherwise obtain `suite_code` from `M3C` tests or `build_worked_example_tests` (`[0_5_3_0_7_0]`). If `suite_code` is empty, return `STRUCTURAL_ONLY_PASS` with `structural_only=True`; else execute `execute_behavioral_cases` (`[0_5_3_0_7_1]`).

## edge_cases_and_invariants

1. **Zero-LLM Guarantee:** `self.llm_calls` starts at `0` and is never incremented; `backend` arguments, if passed by legacy callers, are ignored.
2. **Strict `structural_only` Honesty:** Only `execute_behavioral_cases` with `total_tests > 0` sets `structural_only=False`.
3. **Write-Before-Send Trace Persistence:** When a `TwoRCGBridge` is attached, empirical trace refs are written into `[0_5_0]` before returning results to `m4_laboratory_verification` (`[0_5_4_3]`).

## co_node_boundaries

- **Upstream Premises:** Uses `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) and `run_structural_gates` (`[0_5_3_0_2]`).
- **Co-Nodes:** Coordinates `build_isolated_runner_script` (`[0_5_3_0_5]`) and `capture_execution_traceback` (`[0_5_3_0_6]`).
- **Downstream Dependents:** Emits `BehavioralVerificationResult` (`[0_5_3_0_1]`) consumed by `blame_and_verdict` (`[0_5_3_2]`) and `m4_laboratory_verification` (`[0_5_4_3]`).

## design

```yaml
bases: []
inputs:
  - name: timeout_s
    type: float
    default: "15.0"
    kind: kw_only
    description: "Subprocess timeout in seconds for isolated behavioral verification."
  - name: bridge
    type: "Optional[TwoRCGBridge]"
    default: "None"
    kind: kw_only
    description: "Optional TwoRCGBridge used for O(1) dereference_rcg_refs and trace persistence."
outputs:
  name: runner_instance
  type: IsolatedCodeRunner
  description: "Zero-LLM isolated code runner instance with llm_calls == 0."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: TwoRCGBridge
    contract: "dereference_rcg_refs(ref_ids)"
    description: "Resolves @rcg/... candidate, test, and M1 data artifact references in O(1)."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_structural_gates
    name: run_structural_gates
    contract: "Tuple[bool, str, List[str]]"
    description: "Executes Stage 1 AST, scope, OOP, contract, and composer delegation gates."
sub_nodes:
  - build_worked_example_tests
  - execute_behavioral_cases
  - verify_exception_and_component_fast
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`IsolatedCodeRunner`).
