---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.execute_behavioral_cases
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: execute_behavioral_cases
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_7_IsolatedCodeRunner/node_0_5_3_0_7_1_execute_behavioral_cases/CORE_0_5_3_0_7_1_execute_behavioral_cases.md
super_node:
    name: IsolatedCodeRunner
    path: ../CORE_0_5_3_0_7_IsolatedCodeRunner.md
sub_nodes: []
---

# CORE 0_5_3_0_7_1 — execute_behavioral_cases

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.execute_behavioral_cases
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [IsolatedCodeRunner](../CORE_0_5_3_0_7_IsolatedCodeRunner.md)

## sub_nodes

*(none yet)*

## definition

Zero-LLM isolated execution method on `IsolatedCodeRunner` (`m4_llm_calls == 0`). Synthesizes a self-contained runner via `build_isolated_runner_script` (`[0_5_3_0_5]`), executes it inside an isolated `python -I -B` subprocess (or injected Cloud Tower `run_probe_fn`) under `timeout_s`, parses `GENERAL_LAB_JSON:` + `LeafWitness` rows through `capture_execution_traceback` (`[0_5_3_0_6]`), sets `is_non_crashing_value_mismatch` when all failures are `AssertionError` or `ExpectedExceptionMissing`, persists empirical trace refs into `[0_5_0]`, and returns `BehavioralVerificationResult` (`[0_5_3_0_1]`) with `structural_only=False` whenever `total_tests > 0`.

## rcg_reads_and_writes

- **Reads via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`):** Resolves `@rcg/...` candidate code and `M3C` test suite refs when provided as reference URIs.
- **Writes to `ActiveRCGCircuit` (`[0_5_0_2]`) / `RCG 1` (`[0_5_0_0]`):** Persists empirical execution trace ref `@rcg/lab/trace/<primary_sym>` (pass counts, offending symbols, witness table block, bounded counterexample trace) before returning `BehavioralVerificationResult` (`[0_5_3_0_1]`).

## algorithm_and_logic

1. Resolve `eff_timeout = float(self.timeout_s if timeout_s is None else timeout_s)` and normalize `syms = [str(s) for s in target_symbols if str(s)]` with `primary_sym = syms[0] if syms else "module"`.
2. Build `runner_script = build_isolated_runner_script(candidate_code, test_code, syms)` (`[0_5_3_0_5]`).
3. Execute either `run_probe_fn(runner_script, f"general-lab-{primary_sym}")` or `subprocess.run([sys.executable, "-I", "-B", str(script_path)], capture_output=True, text=True, timeout=eff_timeout)` inside `tempfile.TemporaryDirectory()`.
4. On `subprocess.TimeoutExpired`, call `capture_execution_traceback` with `timed_out=True` and return `BehavioralVerificationResult(passed=False, stage_reached="timeout", total_tests=1, failures=failures, llm_calls=0, structural_only=False, ...)`.
5. Call `capture_execution_traceback(rc, raw_out, raw_err, primary_symbol=primary_sym)` (`[0_5_3_0_6]`) and decode `GENERAL_LAB_JSON:` `io_witness_rows` into `List[LeafWitness]`; render `witness_report_block` via `format_structured_witness_report(primary_sym, witnesses)` when `len(witnesses) >= 2` (preserving `WITNESS_TABLE_JSON:`).
6. Compute `is_ncvm = bool(failures) and all(f.error_type in ("AssertionError", "ExpectedExceptionMissing") for f in failures)`.
7. Persist trace record into `[0_5_0]` if `self.bridge` is attached, set `structural_only = (total_n == 0)`, and return `BehavioralVerificationResult(..., llm_calls=0, is_non_crashing_value_mismatch=is_ncvm, structural_only=structural_only)`.

## edge_cases_and_invariants

1. **Empty Suite Guard:** If `total_tests == 0` in `GENERAL_LAB_JSON:`, `passed` MUST be `False` and `structural_only` MUST remain `True` so empty test files never earn behavioral certainty.
2. **Zero-LLM Execution:** `llm_calls` is strictly `0` regardless of pass, fail, crash, or timeout.
3. **Deterministic Witness Extraction:** `LeafWitness` rows retain exact parameter names bound from `candidate_code` AST for downstream `mechanical_solvers` (`[0_5_3_1]`).

## co_node_boundaries

- **Upstream Premises:** Consumes `runner_script` from `build_isolated_runner_script` (`[0_5_3_0_5]`) and `IO_CASES` from `build_worked_example_tests` (`[0_5_3_0_7_0]`) or `M3C`.
- **Co-Nodes:** Delegates traceback/crash parsing to `capture_execution_traceback` (`[0_5_3_0_6]`).
- **Downstream Dependents:** Emits `BehavioralVerificationResult` (`[0_5_3_0_1]`) to `blame_and_verdict` (`[0_5_3_2]`).

## design

```yaml
inputs:
  - name: self
    type: IsolatedCodeRunner
    kind: positional_or_keyword
    description: "Enclosing IsolatedCodeRunner instance."
  - name: candidate_code
    type: str
    kind: positional_or_keyword
    description: "Candidate Python implementation code."
  - name: test_code
    type: str
    kind: positional_or_keyword
    description: "Executable test suite (IO_CASES, test_*, or unittest.TestCase)."
  - name: target_symbols
    type: "Sequence[str]"
    kind: positional_or_keyword
    description: "Ordered target symbol names under verification."
  - name: run_probe_fn
    type: "Optional[Callable[[str, str], Tuple[int, str, str]]]"
    default: "None"
    kind: kw_only
    description: "Optional Cloud Tower remote probe callback returning (rc, stdout, stderr)."
  - name: timeout_s
    type: "Optional[float]"
    default: "None"
    kind: kw_only
    description: "Optional per-call subprocess timeout override in seconds."
outputs:
  name: verification_result
  type: BehavioralVerificationResult
  description: "Structured execution result with llm_calls == 0 and structural_only == False when total_tests > 0."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.build_isolated_runner_script
    name: build_isolated_runner_script
    contract: "str"
    description: "Synthesizes the isolated script executed by execute_behavioral_cases."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.capture_execution_traceback
    name: capture_execution_traceback
    contract: "Tuple[List[TestCaseFailure], List[str], str]"
    description: "Parses failures, offending symbols, and bounded traces from subprocess output."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`IsolatedCodeRunner.execute_behavioral_cases`).
