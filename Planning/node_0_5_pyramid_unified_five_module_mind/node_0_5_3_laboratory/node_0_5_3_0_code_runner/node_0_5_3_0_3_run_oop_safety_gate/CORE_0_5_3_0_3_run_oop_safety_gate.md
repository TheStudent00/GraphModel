---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_oop_safety_gate
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: run_oop_safety_gate
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_3_run_oop_safety_gate/CORE_0_5_3_0_3_run_oop_safety_gate.md
super_node:
    name: code_runner
    path: ../CORE_0_5_3_0_code_runner.md
sub_nodes: []
---

# CORE 0_5_3_0_3 — run_oop_safety_gate

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_oop_safety_gate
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

Zero-LLM AST safety gate (`m4_llm_calls == 0`) inspecting class definitions, method scopes, and top-level definitions in `candidate_code`. Verifies class base inheritance against module classes and `_KNOWN_SAFE_BASES`, detects duplicate top-level symbol definitions when `check_duplicate_top_level=True`, validates `self.<method>()` calls against class lineage attributes and `allowed_self_methods` scoped to `target_method_name`, skips classes listed in `skip_class_names`, and rejects circular calls to `forbidden_super_nodes`. Returns `(ok: bool, errors: List[str])`.

## rcg_reads_and_writes

- **Reads:** Consumes `candidate_code`, `forbidden_super_nodes` derived from unbuilt `super_node` `@rcg/...` headers (`sub_node_of`), and `allowed_self_methods` collected from co-node method specs in the same `owner_class`.
- **Writes:** Supplies `Tuple[bool, List[str]]` errors to `run_structural_gates` (`[0_5_3_0_2]`) and `IsolatedCodeRunner.verify_exception_and_component_fast` (`[0_5_3_0_7_2]`).

## algorithm_and_logic

1. Parse `candidate_code` with `ast.parse`; return `(False, [f"SyntaxError: {exc}"])` on failure.
2. If `check_duplicate_top_level` is `True`, scan `tree.body` for `FunctionDef`, `AsyncFunctionDef`, and `ClassDef` names; record an error whenever a top-level symbol name appears more than once (`lines L1 and L2`).
3. Index top-level classes in `module_classes` and collect `all_class_methods`. For standalone top-level methods (first parameter `self`), scoped by `eff_target = target_method_name`, collect `self.<attr>` assignment targets plus `allowed_self_methods | {stmt.name} | all_class_methods`, and flag any `self.<attr>()` call missing from that set.
4. For each class `cls` in `module_classes` not in `skip_class_names`:
   - Walk base classes iteratively (`_lineage`) checking each `ast.Name` base against `module_classes` or `_KNOWN_SAFE_BASES = {"object", "Exception", "BaseException", "ValueError", "TypeError", "KeyError", "RuntimeError", "IndexError", "AttributeError", "LookupError", "ArithmeticError"}`.
   - Skip `self.<attr>()` validation if `has_unknown_base` is `True` or any class in lineage defines `__getattr__` / `__getattribute__`.
   - Aggregate `valid_attrs` across the lineage from `allowed_self_methods`, method names, `self.<attr>` assignments (`Assign`, `AnnAssign`, `AugAssign`), and class-body attribute assignments.
   - Walk methods of `cls` (filtered to `eff_target` when provided) and flag unresolved `self.<attr>()` calls.
5. Scan the entire AST for `ast.Call` nodes whose `func` is an `ast.Name` in `forbidden_super_nodes` and record `"Circular call to unbuilt super_node `<name>()` (line N)"`.
6. Return `(len(errors) == 0, errors)`.

## edge_cases_and_invariants

1. **Unknown External Bases & Dynamic Lookup:** Classes inheriting external bases outside `_KNOWN_SAFE_BASES` or defining `__getattr__`/`__getattribute__` avoid false-positive `self.<method>()` errors while still undergoing duplicate-definition and `forbidden_super_nodes` checks.
2. **Thin-Wrapper Exemption:** Callers pass `component_class` names via `skip_class_names` when checking thin-wrapper functions that reference an external component class.
3. **Zero-LLM Execution:** Pure AST traversal (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** `candidate_code` and OOP scope parameters resolved from `@rcg/node/*` specs.
- **Co-Nodes:** Invoked directly by `run_structural_gates` (`[0_5_3_0_2]`) and `verify_exception_and_component_fast` (`[0_5_3_0_7_2]`).
- **Downstream Dependents:** Errors populate `BehavioralVerificationResult.structural_errors` (`[0_5_3_0_1]`).

## design

```yaml
inputs:
  - name: candidate_code
    type: str
    kind: positional_or_keyword
    description: "Python source snippet or assembled module to inspect."
  - name: forbidden_super_nodes
    type: "Sequence[str]"
    default: "()"
    kind: kw_only
    description: "Unbuilt super_node symbol names that must not be called circularly."
  - name: check_duplicate_top_level
    type: bool
    default: "True"
    kind: kw_only
    description: "Whether to fail on duplicate top-level def/async def/class declarations."
  - name: allowed_self_methods
    type: "Optional[Sequence[str]]"
    default: "None"
    kind: kw_only
    description: "Additional valid self.<method> names permitted during isolated method checks."
  - name: target_method_name
    type: "Optional[str]"
    default: "None"
    kind: kw_only
    description: "Restricts self.<method>() checking to a single method name when specified."
  - name: skip_class_names
    type: "Sequence[str]"
    default: "()"
    kind: kw_only
    description: "Class names excluded from self.<method>() attribute checks."
outputs:
  name: oop_gate_result
  type: "Tuple[bool, List[str]]"
  description: "(ok, errors) tuple reporting duplicate defs, unresolved self.<method>() calls, and circular super_node calls."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_structural_gates
    name: run_structural_gates
    contract: "Tuple[bool, str, List[str]]"
    description: "Orchestrates run_oop_safety_gate alongside AST, contract, and delegation gates."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`run_oop_safety_gate`).
