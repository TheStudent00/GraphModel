---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.verify_exception_and_component_fast
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: verify_exception_and_component_fast
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_7_IsolatedCodeRunner/node_0_5_3_0_7_2_verify_exception_and_component_fast/CORE_0_5_3_0_7_2_verify_exception_and_component_fast.md
super_node:
    name: IsolatedCodeRunner
    path: ../CORE_0_5_3_0_7_IsolatedCodeRunner.md
sub_nodes: []
---

# CORE 0_5_3_0_7_2 — verify_exception_and_component_fast

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.IsolatedCodeRunner.verify_exception_and_component_fast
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

Deterministic zero-LLM fast structural verification method on `IsolatedCodeRunner` (`m4_llm_calls == 0`) handling two non-behavioral node classes: (1) custom exception declarations (AST parse, isolated compile/exec, `issubclass(..., BaseException)` check, and `obj("probe")` instantiation check) and (2) `oop_role == "component_class"` data/container classes (`ast.ClassDef` presence check, stub-container merging against `deps_code`, and `run_oop_safety_gate`). Explicitly sets `structural_only=True` whenever zero behavioral `IO_CASES` ran so syntax-only checks never earn behavioral certainty.

## rcg_reads_and_writes

- **Reads:** Consumes `node_name`, `candidate_code`, `node_kind` (`"exception"` vs `"component_class"`), `deps_code`, and OOP scope parameters (`forbidden_super_nodes`, `allowed_self_methods`, `target_method_name`, `skip_class_names`).
- **Writes:** Returns `BehavioralVerificationResult` (`[0_5_3_0_1]`) with `structural_only=True` and `llm_calls=0`, consumed by `blame_and_verdict` (`[0_5_3_2]`) to enforce the `<0.70` structural certainty ceiling rather than `Rung 0` behavioral credit.

## algorithm_and_logic

1. Branch on `mode` (`"exception"` when `is_exception_node` else `"component_class"`):
2. **Exception fast gate (`stage_reached = "exception_fast_gate"`):**
   - Parse and `exec` `candidate_code` inside an isolated empty namespace `ns = {}`.
   - Confirm `node_name in ns`, `isinstance(obj, type) and issubclass(obj, BaseException)`, and `isinstance(obj("probe"), BaseException)`.
   - On any failure return `BehavioralVerificationResult(passed=False, stage_reached="exception_fast_gate", passed_tests=0, total_tests=1, structural_ok=False, structural_errors=[msg], llm_calls=0, structural_only=True, ...)`.
   - On pass return `BehavioralVerificationResult(passed=True, stage_reached="exception_fast_gate", passed_tests=1, total_tests=1, structural_ok=True, llm_calls=0, structural_only=True, report="EXCEPTION_FAST_PASS ...")`.
3. **Component class fast gate (`stage_reached = "component_class_fast_gate"`):**
   - Parse `candidate_code` and require an `ast.ClassDef` with `name == node_name`.
   - If `deps_code` is non-empty and `candidate_code` is a single stub container class already present in `deps_code`, check `deps_code`; otherwise combine `deps_code` + `candidate_code`.
   - Call `run_oop_safety_gate` (`[0_5_3_0_3]`) with `check_duplicate_top_level=True` and OOP scope args.
   - Return `BehavioralVerificationResult(..., structural_ok=oop_ok, llm_calls=0, structural_only=True, report="COMPONENT_CLASS_FAST_PASS ...")`.

## edge_cases_and_invariants

1. **Strict `structural_only=True` Guarantee:** Even when `passed=True` (`EXCEPTION_FAST_PASS` or `COMPONENT_CLASS_FAST_PASS`), `structural_only` MUST remain `True` because zero behavioral `IO_CASES` ran.
2. **Exception Constructor Signature:** Exceptions requiring >1 positional arg that fail `obj("probe")` are caught cleanly and reported in `structural_errors` rather than crashing the verifier.
3. **Zero-LLM Execution:** Pure AST + isolated `exec` check (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Invoked by `IsolatedCodeRunner` (`[0_5_3_0_7]`) for exception and `component_class` nodes lacking behavioral test suites.
- **Co-Nodes:** Calls `run_oop_safety_gate` (`[0_5_3_0_3]`).
- **Downstream Dependents:** Output `BehavioralVerificationResult` (`[0_5_3_0_1]`) feeds `exclude_exception_class_symbols` and `classify_structural_vs_behavioral_tier` in `blame_and_verdict` (`[0_5_3_2]`).

## design

```yaml
inputs:
  - name: self
    type: IsolatedCodeRunner
    kind: positional_or_keyword
    description: "Enclosing IsolatedCodeRunner instance."
  - name: node_name
    type: str
    kind: positional_or_keyword
    description: "Planned exception or component_class symbol name."
  - name: candidate_code
    type: str
    kind: positional_or_keyword
    description: "Candidate Python class definition source."
  - name: node_kind
    type: str
    default: '"exception"'
    kind: kw_only
    description: "Discriminator selecting 'exception' or 'component_class' fast structural verification."
  - name: deps_code
    type: str
    default: '""'
    kind: kw_only
    description: "Optional verified dependency code merged during component_class OOP safety checks."
  - name: forbidden_super_nodes
    type: "Sequence[str]"
    default: "()"
    kind: kw_only
    description: "Unbuilt super_node names whose invocation is forbidden."
  - name: allowed_self_methods
    type: "Sequence[str]"
    default: "()"
    kind: kw_only
    description: "Allowed self.<method> names for component_class validation."
  - name: target_method_name
    type: "Optional[str]"
    default: "None"
    kind: kw_only
    description: "Optional focal method name scoping self.<method> checks."
  - name: skip_class_names
    type: "Sequence[str]"
    default: "()"
    kind: kw_only
    description: "Class names exempt from self.<method> checks."
outputs:
  name: fast_gate_result
  type: BehavioralVerificationResult
  description: "Fast structural verification result with structural_only=True and llm_calls=0."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_oop_safety_gate
    name: run_oop_safety_gate
    contract: "Tuple[bool, List[str]]"
    description: "Validates component_class definitions and self.<method> scopes."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: "classify_structural_vs_behavioral_tier"
    description: "Reads structural_only=True to keep structural checks below behavioral certainty."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`IsolatedCodeRunner.verify_exception_and_component_fast`).
