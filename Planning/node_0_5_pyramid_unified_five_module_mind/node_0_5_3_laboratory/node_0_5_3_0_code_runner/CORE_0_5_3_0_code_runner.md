---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: code_runner
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/CORE_0_5_3_0_code_runner.md
super_node:
    name: laboratory
    path: ../CORE_0_5_3_laboratory.md
sub_nodes:
    - name: TestCaseFailure
      path: node_0_5_3_0_0_TestCaseFailure/CORE_0_5_3_0_0_TestCaseFailure.md
    - name: BehavioralVerificationResult
      path: node_0_5_3_0_1_BehavioralVerificationResult/CORE_0_5_3_0_1_BehavioralVerificationResult.md
    - name: run_structural_gates
      path: node_0_5_3_0_2_run_structural_gates/CORE_0_5_3_0_2_run_structural_gates.md
    - name: run_oop_safety_gate
      path: node_0_5_3_0_3_run_oop_safety_gate/CORE_0_5_3_0_3_run_oop_safety_gate.md
    - name: check_composer_ast_delegation
      path: node_0_5_3_0_4_check_composer_ast_delegation/CORE_0_5_3_0_4_check_composer_ast_delegation.md
    - name: build_isolated_runner_script
      path: node_0_5_3_0_5_build_isolated_runner_script/CORE_0_5_3_0_5_build_isolated_runner_script.md
    - name: capture_execution_traceback
      path: node_0_5_3_0_6_capture_execution_traceback/CORE_0_5_3_0_6_capture_execution_traceback.md
    - name: IsolatedCodeRunner
      path: node_0_5_3_0_7_IsolatedCodeRunner/CORE_0_5_3_0_7_IsolatedCodeRunner.md
---

# CORE 0_5_3_0 — code_runner

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [laboratory](../CORE_0_5_3_laboratory.md)

## sub_nodes

- [TestCaseFailure](node_0_5_3_0_0_TestCaseFailure/CORE_0_5_3_0_0_TestCaseFailure.md) — Dataclass (`@dataclass`) representing a single structured failing test case (`IO_CASES[i]:<symbol>`, `test_*` function, `unittest.TestCase` method, `suite_timeout`, or `runner_crash`) captured by `code_runner` (`[0_5_3_0]`) with zero LLM calls (`m4_llm_calls == 0`).
- [BehavioralVerificationResult](node_0_5_3_0_1_BehavioralVerificationResult/CORE_0_5_3_0_1_BehavioralVerificationResult.md) — Dataclass (`@dataclass`) capturing the complete zero-LLM isolated execution and structural verification outcome produced by `IsolatedCodeRunner` (`[0_5_3_0_7]`).
- [run_structural_gates](node_0_5_3_0_2_run_structural_gates/CORE_0_5_3_0_2_run_structural_gates.md) — Zero-LLM deterministic Stage 1 gate orchestrator (`m4_llm_calls == 0`) that validates candidate Python code before any subprocess execution.
- [run_oop_safety_gate](node_0_5_3_0_3_run_oop_safety_gate/CORE_0_5_3_0_3_run_oop_safety_gate.md) — Zero-LLM AST safety gate (`m4_llm_calls == 0`) inspecting class definitions, method scopes, and top-level definitions in `candidate_code`.
- [check_composer_ast_delegation](node_0_5_3_0_4_check_composer_ast_delegation/CORE_0_5_3_0_4_check_composer_ast_delegation.md) — Zero-LLM AST delegation verifier (`m4_llm_calls == 0`) ensuring non-leaf composer `super_node`s genuinely invoke their verified direct `sub_node` callables rather than re-implementing or shadowing them inline or returning bare constants.
- [build_isolated_runner_script](node_0_5_3_0_5_build_isolated_runner_script/CORE_0_5_3_0_5_build_isolated_runner_script.md) — Zero-LLM deterministic Python subprocess script generator (`m4_llm_calls == 0`).
- [capture_execution_traceback](node_0_5_3_0_6_capture_execution_traceback/CORE_0_5_3_0_6_capture_execution_traceback.md) — Zero-LLM deterministic parser (`m4_llm_calls == 0`) that inspects subprocess exit code `rc`, `raw_stdout`, `raw_stderr`, `GENERAL_LAB_JSON:` payloads, and Python traceback frames (`File "...", line N, in <fn>` and `-> in <fn> line N`).
- [IsolatedCodeRunner](node_0_5_3_0_7_IsolatedCodeRunner/CORE_0_5_3_0_7_IsolatedCodeRunner.md) — Zero-LLM isolated execution engine (`timeout_s: float = 15.0`, `llm_calls: int = 0`) implementing `GeneralLabVerifier` semantics inside `code_runner` (`[0_5_3_0]`).

## definition

Strictly zero-LLM deterministic code runner and structural checker (`Research/pyramid_graph_model/laboratory/code_runner.py`; compat `per_node_lab_verifier.py` + `general_lab_verifier.py`). Executes `M3C` `IO_CASES` / `unittest` suites and `M1` verbatim `@rcg/input_analysis/data/*` worked examples in isolated `python -I -B` subprocesses (`m4_llm_calls == 0`), enforces deterministic AST/arity/OOP/delegation structural gates without granting behavioral certainty, and captures structured exception tracebacks plus `LeafWitness` rows for `blame_and_verdict` (`[0_5_3_2]`).

## rcg_reads_and_writes

- **Reads via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`):** Candidate code refs (`@rcg/code/*`), `M3C` test suite refs (`@rcg/tests/*`), `M1` worked-example data artifacts (`@rcg/input_analysis/data/*`), ratified `PlanPlan` node metadata (`@rcg/plan/<nid>`, including `oop_owner_class` and `oop_method_name`), and `sub_node` signatures (`@rcg/sub_node/*`).
- **Writes to `ActiveRCGCircuit` (`[0_5_0_2]`) and `RCG 1` (`[0_5_0_0]`):** Empirical execution trace refs (`@rcg/lab/trace/<node_id>`), `WITNESS_TABLE_JSON:` rows, and `BehavioralVerificationResult` evidence consumed by `blame_and_verdict` (`[0_5_3_2]`) and `mechanical_solvers` (`[0_5_3_1]`).
- **Connector Edges Read/Prepared:** `data_for` (`M1 -> target`), `sub_node_of` (`sub_node -> super_node`), and trace attribution inputs for `blames_sub_node`.

## algorithm_and_logic

1. Dereference candidate source, ratified `@rcg/plan/<nid>` metadata (`oop_owner_class`, `oop_method_name`), `M3C` suites, and `M1` `@rcg/input_analysis/data/*` worked examples via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`).
2. Run `run_structural_gates` (`[0_5_3_0_2]`) combining AST parse, unbound-name scan, `run_oop_safety_gate` (`[0_5_3_0_3]`), structural contract arity/non-stub checks, and `check_composer_ast_delegation` (`[0_5_3_0_4]`). Structural passes return `STRUCTURAL_OOP_PASS` and set `structural_only=True`.
3. Route exception and `component_class` nodes without behavioral test suites to `IsolatedCodeRunner.verify_exception_and_component_fast` (`[0_5_3_0_7_2]`) with `structural_only=True`.
4. Lower `@rcg/input_analysis/data/*` worked examples via `IsolatedCodeRunner.build_worked_example_tests` (`[0_5_3_0_7_0]`) when no `M3C` suite is supplied, then synthesize the isolated harness with `build_isolated_runner_script` (`[0_5_3_0_5]`) and execute via `IsolatedCodeRunner.execute_behavioral_cases` (`[0_5_3_0_7_1]`), forwarding optional `oop_owner_class` and `oop_method_name` from the ratified `PlanPlan` node so the runner binds explicitly to the declared owning class (resolving shared method names across classes and prefix-stripped method names), supports `owner_class`/`init_args`/`init_kwargs` stateful class instantiation in `IO_CASES`, and scopes `_SelfProxy` to `oop_owner_class` strictly as a stateless fallback.
5. Parse subprocess `rc`, `GENERAL_LAB_JSON:`, `WITNESS_TABLE_JSON:`, and traceback frames through `capture_execution_traceback` (`[0_5_3_0_6]`), returning a `BehavioralVerificationResult` (`[0_5_3_0_1]`) populated with `TestCaseFailure` (`[0_5_3_0_0]`) records and `llm_calls == 0`.

## edge_cases_and_invariants

1. **Strictly Zero-LLM (`m4_llm_calls == 0`):** Zero `generate()` or `mix_batch()` calls anywhere in the module; `BehavioralVerificationResult.llm_calls` and `IsolatedCodeRunner.llm_calls` remain `0`.
2. **Anti-Rubber-Stamp `structural_only` Invariant:** Passing `run_structural_gates` or `verify_exception_and_component_fast` yields `structural_only=True` and never claims behavioral certainty; only `execute_behavioral_cases` with `total_tests > 0` sets `structural_only=False`.
3. **Host Isolation:** Subprocesses execute under `python -I -B` (or an injected Cloud Tower `run_probe_fn`) in a temporary directory with zero host workspace mutation.

## co_node_boundaries

- **Upstream Premises:** Dereferenced candidate implementations, `M3C` `IO_CASES`, and `M1` `@rcg/input_analysis/data/*` refs via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`).
- **Co-Nodes:** Supplies `WITNESS_TABLE_JSON:` and counterexamples to `mechanical_solvers` (`[0_5_3_1]`) and feeds `BehavioralVerificationResult` + offending symbol lists to `blame_and_verdict` (`[0_5_3_2]`).
- **Downstream Dependents:** Invoked by `m4_laboratory_verification` (`[0_5_4_3]`).

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: TwoRCGBridge
    contract: "dereference_rcg_refs(ref_ids)"
    description: "Dereferences @rcg/... candidate code, M3C test suites, and M1 @rcg/input_analysis/data/* worked examples in O(1)."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers
    name: mechanical_solvers
    contract: "WITNESS_TABLE_JSON"
    description: "Consumes structured LeafWitness rows extracted by code_runner for 5-solver board synthesis."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: "BehavioralVerificationResult"
    description: "Classifies structural_only vs behavioral tiers, stamps Rung 0 observations, and writes blames_sub_node connectors."
sub_nodes:
  - TestCaseFailure
  - BehavioralVerificationResult
  - run_structural_gates
  - run_oop_safety_gate
  - check_composer_ast_delegation
  - build_isolated_runner_script
  - capture_execution_traceback
  - IsolatedCodeRunner
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (compat: `Research/pyramid_graph_model/per_node_lab_verifier.py` + `Research/pyramid_graph_model/general_lab_verifier.py`).
