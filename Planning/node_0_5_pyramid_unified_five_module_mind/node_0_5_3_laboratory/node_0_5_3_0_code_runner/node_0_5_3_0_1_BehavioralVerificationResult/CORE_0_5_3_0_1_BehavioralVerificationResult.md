---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.BehavioralVerificationResult
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: BehavioralVerificationResult
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_1_BehavioralVerificationResult/CORE_0_5_3_0_1_BehavioralVerificationResult.md
super_node:
    name: code_runner
    path: ../CORE_0_5_3_0_code_runner.md
sub_nodes: []
---

# CORE 0_5_3_0_1 — BehavioralVerificationResult

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.BehavioralVerificationResult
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

Dataclass (`@dataclass`) capturing the complete zero-LLM isolated execution and structural verification outcome produced by `IsolatedCodeRunner` (`[0_5_3_0_7]`). Combines pass/fail counts, `stage_reached`, structural gate diagnostics, `TestCaseFailure` (`[0_5_3_0_0]`) lists, `LeafWitness` rows plus `WITNESS_TABLE_JSON:` report block, raw subprocess streams, `is_non_crashing_value_mismatch` / `conflict_reports`, explicit `structural_only` anti-rubber-stamp flag, `llm_calls: int = 0`, and `to_dict() -> Dict[str, Any]`.

## rcg_reads_and_writes

- **Reads:** Populated from `run_structural_gates` (`[0_5_3_0_2]`), `capture_execution_traceback` (`[0_5_3_0_6]`), and `LeafWitness` tables emitted by `build_isolated_runner_script` (`[0_5_3_0_5]`).
- **Writes:** Serialized via `to_dict()` into `@rcg/lab/verdict/<node_id>` and `@rcg/lab/trace/<node_id>` in `ActiveRCGCircuit` (`[0_5_0_2]`) and `RCG 1` (`[0_5_0_0]`) so `m4_laboratory_verification` (`[0_5_4_3]`) returns strictly `@rcg/...` references.

## algorithm_and_logic

1. Declare all 17 dataclass fields with safe defaults: `passed: bool`, `stage_reached: str`, `passed_tests: int = 0`, `total_tests: int = 0`, `structural_ok: bool = True`, `structural_errors: List[str] = field(default_factory=list)`, `failures: List[TestCaseFailure] = field(default_factory=list)`, `extracted_witnesses: List[LeafWitness] = field(default_factory=list)`, `witness_report_block: str = ""`, `synthesized_test_code: str = ""`, `raw_stdout: str = ""`, `raw_stderr: str = ""`, `report: str = ""`, `llm_calls: int = 0`, `is_non_crashing_value_mismatch: bool = False`, `conflict_reports: List[Dict[str, Any]] = field(default_factory=list)`, and `structural_only: bool = False`.
2. Implement `to_dict(self) -> Dict[str, Any]`:
   - Call `out = asdict(self)` to convert `TestCaseFailure` and scalar fields.
   - Replace `out["extracted_witnesses"]` with `[w.to_witness_dict() for w in self.extracted_witnesses]` so witness records use their canonical schema.
   - Normalize `out["conflict_reports"]` via `[c.to_dict() if hasattr(c, "to_dict") else dict(c) for c in self.conflict_reports]` for uniform `Dict[str, Any]` serialization.
   - Return `out`.

## edge_cases_and_invariants

1. **Anti-Rubber-Stamp Flag (`structural_only`):** Whenever zero behavioral `IO_CASES` / `test_*` cases executed (`structural_gates`, `exception_fast_gate`, `component_class_fast_gate`, `helper_structural_oop_gate`, or empty suite), `structural_only` MUST be `True`; only executed behavioral runs with `total_tests > 0` set `structural_only=False`.
2. **Zero-LLM Invariant:** `llm_calls` defaults to `0` and MUST remain `0` on every constructed instance.
3. **Conflict Normalization:** `conflict_reports` accepts plain `Dict[str, Any]` entries and cleanly handles legacy `ModuleConflictReport` objects if passed before serialization.

## co_node_boundaries

- **Upstream Premises:** Instantiated by `execute_behavioral_cases` (`[0_5_3_0_7_1]`) and `verify_exception_and_component_fast` (`[0_5_3_0_7_2]`).
- **Co-Nodes:** Wraps `TestCaseFailure` (`[0_5_3_0_0]`) and `LeafWitness` (`[0_5_3_1]`).
- **Downstream Dependents:** Consumed by `blame_and_verdict` (`[0_5_3_2]`) to classify certainty tiers (`<0.70` when `structural_only=True`, `~0.92` / `Rung 0` when behavioral) and route `blames_sub_node`.

## design

```yaml
decorator: dataclass
bases: []
inputs:
  - name: passed
    type: bool
    description: "True iff structural gates passed and either behavioral suite passed or structural-only check succeeded."
  - name: stage_reached
    type: str
    description: "Terminal verification stage ('STRUCTURAL_OOP_PASS', 'behavioral_suite', 'timeout', 'runner_crash', 'structural_gate', 'oop_safety_gate', 'exception_fast_gate', 'component_class_fast_gate')."
  - name: passed_tests
    type: int
    default: "0"
    description: "Count of passing behavioral or structural probe assertions."
  - name: total_tests
    type: int
    default: "0"
    description: "Total executed test cases or structural gate checks."
  - name: structural_ok
    type: bool
    default: "True"
    description: "True when AST parse, unbound-name, OOP safety, contract, and composer delegation gates pass."
  - name: structural_errors
    type: "List[str]"
    default: "field(default_factory=list)"
    description: "Deterministic structural defect diagnostics."
  - name: failures
    type: "List[TestCaseFailure]"
    default: "field(default_factory=list)"
    description: "Structured failing test case records."
  - name: extracted_witnesses
    type: "List[LeafWitness]"
    default: "field(default_factory=list)"
    description: "Per-case I/O and exception witnesses extracted from execution."
  - name: witness_report_block
    type: str
    default: '""'
    description: "Rendered Structured Witness Report containing single-line WITNESS_TABLE_JSON:."
  - name: synthesized_test_code
    type: str
    default: '""'
    description: "Effective test source executed (M3C suite or worked-example IO_CASES)."
  - name: raw_stdout
    type: str
    default: '""'
    description: "Captured subprocess stdout."
  - name: raw_stderr
    type: str
    default: '""'
    description: "Captured subprocess stderr."
  - name: report
    type: str
    default: '""'
    description: "Bounded pass/fail summary report with traceback tails and witness table."
  - name: llm_calls
    type: int
    default: "0"
    description: "LLM call counter; strictly 0 for code_runner."
  - name: is_non_crashing_value_mismatch
    type: bool
    default: "False"
    description: "True iff failures is non-empty and all failures are AssertionError or ExpectedExceptionMissing."
  - name: conflict_reports
    type: "List[Dict[str, Any]]"
    default: "field(default_factory=list)"
    description: "M3B-vs-M3C conflict dictionaries preserved when is_non_crashing_value_mismatch holds on M3C tests."
  - name: structural_only
    type: bool
    default: "False"
    description: "True when no behavioral IO_CASES executed, blocking behavioral certainty promotion."
outputs:
  name: to_dict_result
  type: "Dict[str, Any]"
  description: "BehavioralVerificationResult instance and its to_dict() -> Dict[str, Any] serialized payload."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.TestCaseFailure
    name: TestCaseFailure
    contract: "to_dict() -> Dict[str, Any]"
    description: "Element schema for BehavioralVerificationResult.failures."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: "classify_structural_vs_behavioral_tier(result)"
    description: "Reads structural_only, failures, and conflict_reports to assign certainty tier and blame edges."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`BehavioralVerificationResult`).
