---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.check_composer_ast_delegation
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: check_composer_ast_delegation
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_4_check_composer_ast_delegation/CORE_0_5_3_0_4_check_composer_ast_delegation.md
super_node:
    name: code_runner
    path: ../CORE_0_5_3_0_code_runner.md
sub_nodes: []
---

# CORE 0_5_3_0_4 — check_composer_ast_delegation

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.check_composer_ast_delegation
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

Zero-LLM AST delegation verifier (`m4_llm_calls == 0`) ensuring non-leaf composer `super_node`s genuinely invoke their verified direct `sub_node` callables rather than re-implementing or shadowing them inline or returning bare constants. Returns `None` when delegation is clean (or when `node` is an `in_file` leaf, exception class, or has zero `direct_sub_nodes`), and returns a concrete diagnostic string naming the bypassed `sub_node` on violation.

## rcg_reads_and_writes

- **Reads:** Inspects `isolated_code`, focal composer `node` metadata (`in_file`, `name`), `direct_sub_nodes` (`sub_node_of` edges from `[0_5_0_2]`), and `assembled_deps_code` containing previously verified `sub_node` bodies.
- **Writes:** Feeds any diagnostic failure string into `run_structural_gates` (`[0_5_3_0_2]`) and `BehavioralVerificationResult.structural_errors` (`[0_5_3_0_1]`), preventing fake constant-returning composers from passing structural verification.

## algorithm_and_logic

1. Return `None` immediately if `getattr(node, "in_file", True)` is `True`, `direct_sub_nodes` is empty, `fn_name` is empty, or `fn_name.endswith(("Error", "Exception"))`.
2. Parse `isolated_code` via `ast.parse`; if unparseable return `None` (syntax errors are handled upstream). Locate the matching `FunctionDef` or `AsyncFunctionDef` with `name == fn_name`; if absent return `None`.
3. Walk `fn_node` to collect all called `Name.id` and `Attribute.attr` identifiers into `called_set`.
4. Extract `(sn_name, sn_sig)` tuples from `direct_sub_nodes`. If `assembled_deps_code` is non-empty, parse it and collect `transitively_called` `sub_node` names already invoked by another direct `sub_node` helper so composers are not forced to redundantly call transitive sub-helpers.
5. Prioritize `stage_workers` whose lowercase name tokens intersect `{"eval", "evaluate", "evaluator", "parse", "parser", "process", "processor", "run", "runner", "compute", "execute", "executor", "solve", "dispatch"}` and are not in `transitively_called`; fall back to the first non-transitive `sub_node` (or first `direct_sub_node`).
6. Strip leading docstring from `fn_node.body` and check `returns_only_const` (single `ast.Return` of `ast.Constant`). Compute `missing_workers = [nm for nm, _ in required_workers if nm not in called_set]`.
7. If `returns_only_const` or `missing_workers`, return diagnostic string naming `fn_name` and the primary bypassed `sub_node`; otherwise return `None`.

## edge_cases_and_invariants

1. **Transitive Sub-Node Allowance:** If `direct_sub_nodes` includes helper `A` and helper `B` where `B` is already called inside `A` in `assembled_deps_code`, `B` is placed in `transitively_called` so the composer only needs to invoke `A`.
2. **Method-Call Delegation:** Both bare `callee(...)` (`ast.Name`) and `obj.callee(...)` (`ast.Attribute`) satisfy delegation.
3. **Zero-LLM Execution:** Pure AST check (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Verified `direct_sub_nodes` and `assembled_deps_code` from bottom-up verification order.
- **Co-Nodes:** Called by `run_structural_gates` (`[0_5_3_0_2]`) and non-regression repair guards.
- **Downstream Dependents:** Diagnostic string prevents un-delegated composers from reaching behavioral or `Rung 0` pass status.

## design

```yaml
inputs:
  - name: isolated_code
    type: str
    kind: positional_or_keyword
    description: "Isolated source code of the non-leaf composer super_node."
  - name: node
    type: Any
    kind: positional_or_keyword
    description: "Composer node specification carrying in_file and name attributes."
  - name: direct_sub_nodes
    type: "Sequence[Any]"
    kind: positional_or_keyword
    description: "Direct sub_node records or dicts expected to be invoked by the composer."
  - name: assembled_deps_code
    type: str
    default: '""'
    kind: positional_or_keyword
    description: "Verified dependency code inspected for transitive calls among direct_sub_nodes."
outputs:
  name: delegation_diagnostic
  type: "Optional[str]"
  description: "None when delegation is valid, or a concrete diagnostic string naming the bypassed sub_node."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_structural_gates
    name: run_structural_gates
    contract: "Tuple[bool, str, List[str]]"
    description: "Invokes check_composer_ast_delegation as the final Stage 1 structural gate."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`check_composer_ast_delegation`).
