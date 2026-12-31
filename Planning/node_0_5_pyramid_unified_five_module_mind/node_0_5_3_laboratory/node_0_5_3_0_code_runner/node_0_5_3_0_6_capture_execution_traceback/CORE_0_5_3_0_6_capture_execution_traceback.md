---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.capture_execution_traceback
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: capture_execution_traceback
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_6_capture_execution_traceback/CORE_0_5_3_0_6_capture_execution_traceback.md
super_node:
    name: code_runner
    path: ../CORE_0_5_3_0_code_runner.md
sub_nodes: []
---

# CORE 0_5_3_0_6 — capture_execution_traceback

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.capture_execution_traceback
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

Zero-LLM deterministic parser (`m4_llm_calls == 0`) that inspects subprocess exit code `rc`, `raw_stdout`, `raw_stderr`, `GENERAL_LAB_JSON:` payloads, and Python traceback frames (`File "...", line N, in <fn>` and `-> in <fn> line N`). Decodes typed JSON failure values into `List[TestCaseFailure]` (`[0_5_3_0_0]`), classifies `TimeoutExpired` and `RunnerError` cleanly, extracts an ordered deduplicated list of offending non-test symbols, and returns `(failures, offending_symbols, bounded_trace)`.

## rcg_reads_and_writes

- **Reads:** Consumes `rc`, `raw_stdout`, `raw_stderr`, `primary_symbol`, and optional `timed_out` / `timeout_s` from `execute_behavioral_cases` (`[0_5_3_0_7_1]`).
- **Writes:** Supplies `(failures, offending_symbols, bounded_trace)` for `BehavioralVerificationResult` (`[0_5_3_0_1]`) and `@rcg/lab/trace/<node_id>` so `blame_and_verdict` (`[0_5_3_2]`) routes `blames_sub_node` connectors directly to the deepest offending non-test symbol.

## algorithm_and_logic

1. If `timed_out` is `True`, construct a single `TestCaseFailure(test_name="suite_timeout", target_symbol=primary_symbol, error_type="TimeoutExpired", message=f"Behavioral test suite timed out after {timeout_s:.1f}s", traceback=tail_trace)` and return `([failure], [primary_symbol], tail_trace)`.
2. Scan `reversed((raw_stdout + "\n" + raw_stderr).splitlines())` for `"GENERAL_LAB_JSON:"` and parse the trailing JSON object.
3. If no valid `GENERAL_LAB_JSON:` payload exists, construct `TestCaseFailure(test_name="runner_crash", target_symbol=primary_symbol, error_type="RunnerError", message=f"Runner exited rc={rc} without GENERAL_LAB_JSON", traceback=err_tail)` where `err_tail` is bounded to the final 800 characters of combined output, extract frames from `err_tail`, and return `([failure], offending_symbols, err_tail)`.
4. Decode each item in `payload.get("failures", [])` using typed JSON decoding (`bool`, `int`, `float`, `float_str`, `tuple`, `set`, `dict`, `repr`) into `TestCaseFailure` instances.
5. Extract Python stack frames from each failure's `traceback` and `raw_stderr` matching `File "...", line N, in <fn>` and `-> in <fn> line N`; filter out runner/test wrapper frames (`<module>`, `<lab_tests>`, `<candidate>`, `test_*`), preserve deepest-first/ordered unique non-test callable symbols (appending `f.target_symbol` fallback), and format a bounded counterexample trace (`<= 1200` chars).
6. Return `(failures, offending_symbols, bounded_trace)`.

## edge_cases_and_invariants

1. **Test Wrapper Filtering:** Frames named `<module>`, `<lab_tests>`, `<candidate>`, or `test_*` never pollute `offending_symbols` when an inner helper symbol appears in the traceback.
2. **Bounded Trace:** `bounded_trace` is deterministically truncated with tail preservation (`<= 1200` chars) so large stack traces never bloat `RCG` headers.
3. **Zero-LLM Parsing:** Pure string/JSON/regex parsing (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Raw subprocess outputs and `GENERAL_LAB_JSON:` from `build_isolated_runner_script` (`[0_5_3_0_5]`) via `execute_behavioral_cases` (`[0_5_3_0_7_1]`).
- **Co-Nodes:** Produces `TestCaseFailure` (`[0_5_3_0_0]`) lists for `BehavioralVerificationResult` (`[0_5_3_0_1]`).
- **Downstream Dependents:** `offending_symbols` feeds `route_implicated_subnode_blame` in `blame_and_verdict` (`[0_5_3_2]`).

## design

```yaml
inputs:
  - name: rc
    type: int
    kind: positional_or_keyword
    description: "Subprocess exit code returned by python -I -B or run_probe_fn."
  - name: raw_stdout
    type: str
    kind: positional_or_keyword
    description: "Captured standard output text from subprocess execution."
  - name: raw_stderr
    type: str
    kind: positional_or_keyword
    description: "Captured standard error text from subprocess execution."
  - name: primary_symbol
    type: str
    default: '"module"'
    kind: kw_only
    description: "Fallback symbol name when a failure record or crash omits target_symbol."
  - name: timed_out
    type: bool
    default: "False"
    kind: kw_only
    description: "True when subprocess execution raised TimeoutExpired."
  - name: timeout_s
    type: float
    default: "15.0"
    kind: kw_only
    description: "Timeout threshold in seconds used in TimeoutExpired diagnostics."
outputs:
  name: parsed_traceback
  type: "Tuple[List[TestCaseFailure], List[str], str]"
  description: "(failures, offending_symbols, bounded_trace) parsed deterministically from runner output."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.TestCaseFailure
    name: TestCaseFailure
    contract: "dataclass"
    description: "Structured failure record instantiated for each failing case, crash, or timeout."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: "route_implicated_subnode_blame"
    description: "Uses offending_symbols and bounded_trace to emit blames_sub_node edges."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`capture_execution_traceback`).
