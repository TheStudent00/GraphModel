---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.TestCaseFailure
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: TestCaseFailure
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_0_TestCaseFailure/CORE_0_5_3_0_0_TestCaseFailure.md
super_node:
    name: code_runner
    path: ../CORE_0_5_3_0_code_runner.md
sub_nodes: []
---

# CORE 0_5_3_0_0 — TestCaseFailure

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.TestCaseFailure
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [code_runner](../CORE_0_5_3_0_code_runner.md)

## sub_nodes

*(none yet)*

## definition

Dataclass (`@dataclass`) representing a single structured failing test case (`IO_CASES[i]:<symbol>`, `test_*` function, `unittest.TestCase` method, `suite_timeout`, or `runner_crash`) captured by `code_runner` (`[0_5_3_0]`) with zero LLM calls (`m4_llm_calls == 0`). Carries typed decoded `args`, `kwargs`, `expected`, `expected_exc`, `observed`, `observed_exc`, `error_type`, `message`, and bounded `traceback`, and exposes `to_dict() -> Dict[str, Any]` for lossless serialization into `BehavioralVerificationResult` (`[0_5_3_0_1]`) and `ActiveRCGCircuit` (`[0_5_0_2]`).

## rcg_reads_and_writes

- **Reads:** Consumes decoded JSON failure payloads produced inside `build_isolated_runner_script` (`[0_5_3_0_5]`) and normalized by `capture_execution_traceback` (`[0_5_3_0_6]`).
- **Writes:** Serialized via `to_dict()` into `@rcg/lab/trace/<node_id>` empirical trace artifacts in `ActiveRCGCircuit` (`[0_5_0_2]`), `ModuleConflictReport` conflict payloads, and `blames_sub_node` counterexample attachments in `blame_and_verdict` (`[0_5_3_2]`).

## algorithm_and_logic

1. Store mandatory identity and diagnostic fields: `test_name: str`, `target_symbol: str`, `error_type: str`, and `message: str`.
2. Store optional execution context with safe isolated defaults: `traceback: str = ""`, `args: List[Any] = field(default_factory=list)`, `kwargs: Dict[str, Any] = field(default_factory=dict)`, `expected: Any = None`, `expected_exc: Optional[str] = None`, `observed: Any = None`, and `observed_exc: Optional[str] = None`.
3. Implement `to_dict(self) -> Dict[str, Any]` using `dataclasses.asdict(self)` so nested lists, dicts, decoded tuples/sets, and `None`/string exception names convert cleanly to JSON-compatible primitives without mutating host state.

## edge_cases_and_invariants

1. **Distinct `field(default_factory=...)` Mutable Defaults:** `args` and `kwargs` MUST use `field(default_factory=list)` and `field(default_factory=dict)` so separate `TestCaseFailure` instances never share mutable state.
2. **Non-Crashing Mismatch Preservation:** When `error_type` is `"AssertionError"` or `"ExpectedExceptionMissing"`, `expected` / `expected_exc` and `observed` / `observed_exc` stay populated so `blame_and_verdict` (`[0_5_3_2]`) can flag `is_non_crashing_value_mismatch` and `CONFLICT_FLAGGED_M3B_VS_M3C` without guessing.
3. **Zero-LLM Construction:** Pure data container; issues zero model calls (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Populated by `capture_execution_traceback` (`[0_5_3_0_6]`) from `GENERAL_LAB_JSON:` failure dicts.
- **Co-Nodes:** Stored in `BehavioralVerificationResult.failures` (`[0_5_3_0_1]`).
- **Downstream Dependents:** Inspected by `blame_and_verdict` (`[0_5_3_2]`) to construct `ModuleConflictReport` and `blames_sub_node` connectors.

## design

```yaml
decorator: dataclass
bases: []
inputs:
  - name: test_name
    type: str
    description: "Case identifier such as 'IO_CASES[0]:sym', 'test_case', 'suite_timeout', or 'runner_crash'."
  - name: target_symbol
    type: str
    description: "Planned callable or class symbol targeted by the failing check."
  - name: error_type
    type: str
    description: "Exception class name or failure tag (e.g. 'AssertionError', 'ExpectedExceptionMissing', 'TimeoutExpired', 'RunnerError')."
  - name: message
    type: str
    description: "Human-readable diagnostic summary of the mismatch or raised exception."
  - name: traceback
    type: str
    default: '""'
    description: "Captured Python traceback string bounded by capture_execution_traceback."
  - name: args
    type: "List[Any]"
    default: "field(default_factory=list)"
    description: "Decoded positional arguments passed to target_symbol."
  - name: kwargs
    type: "Dict[str, Any]"
    default: "field(default_factory=dict)"
    description: "Decoded keyword arguments passed to target_symbol."
  - name: expected
    type: Any
    default: "None"
    description: "Decoded expected return value when no exception was expected."
  - name: expected_exc
    type: "Optional[str]"
    default: "None"
    description: "Expected exception class name when the case specifies an exception oracle."
  - name: observed
    type: Any
    default: "None"
    description: "Decoded observed return value when the call returned normally."
  - name: observed_exc
    type: "Optional[str]"
    default: "None"
    description: "Observed exception class name when the call raised."
outputs:
  name: to_dict_result
  type: "Dict[str, Any]"
  description: "Dataclass instance representing one failing test case and its to_dict() -> Dict[str, Any] JSON-ready dictionary."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.BehavioralVerificationResult
    name: BehavioralVerificationResult
    contract: "failures: List[TestCaseFailure]"
    description: "Aggregates failing case records alongside structural status and witness tables."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.capture_execution_traceback
    name: capture_execution_traceback
    contract: "Tuple[List[TestCaseFailure], List[str], str]"
    description: "Instantiates TestCaseFailure records from runner JSON and traceback output."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`TestCaseFailure`).
