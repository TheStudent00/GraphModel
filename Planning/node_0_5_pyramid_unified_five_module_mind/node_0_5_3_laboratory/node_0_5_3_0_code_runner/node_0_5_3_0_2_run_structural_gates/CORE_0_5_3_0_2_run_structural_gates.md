---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_structural_gates
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: run_structural_gates
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/node_0_5_3_0_2_run_structural_gates/CORE_0_5_3_0_2_run_structural_gates.md
super_node:
    name: code_runner
    path: ../CORE_0_5_3_0_code_runner.md
sub_nodes: []
---

# CORE 0_5_3_0_2 — run_structural_gates

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_structural_gates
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

Zero-LLM deterministic Stage 1 gate orchestrator (`m4_llm_calls == 0`) that validates candidate Python code before any subprocess execution. Runs: (1) `ast.parse` syntax verification, (2) lexical scope unbound-name scan (excluding Python builtins, `True`/`False`/`None`, module imports/defs, local parameters/bindings, and `extra_known_globals`), (3) `run_oop_safety_gate` (`[0_5_3_0_3]`), (4) `run_structural_contract_gate` (symbol existence, non-stub function bodies, exception class check, positional arity match), and (5) `check_composer_ast_delegation` (`[0_5_3_0_4]`). Returns `(ok: bool, stage_tag: str, structural_errors: List[str])`, yielding `stage_tag == "STRUCTURAL_OOP_PASS"` on pass and never awarding behavioral certainty (`structural_only=True`).

## rcg_reads_and_writes

- **Reads via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`):** Candidate isolated/assembled code (`@rcg/code/*`), `node_specs` (`@rcg/node/*`), `extra_known_globals` from verified `co-node` / `sub_node` bindings (`sub_node_of`), and `direct_sub_nodes` signatures.
- **Writes:** Produces deterministic `(ok, stage_tag, structural_errors)` diagnostics consumed by `IsolatedCodeRunner` (`[0_5_3_0_7]`) and tagged `structural_only=True` in `BehavioralVerificationResult` (`[0_5_3_0_1]`) for `blame_and_verdict` (`[0_5_3_2]`).

## algorithm_and_logic

1. Parse `candidate_code` via `ast.parse(str(candidate_code or ""))`. On `SyntaxError`, return `(False, "syntax_error", [f"SyntaxError: {exc}"])`.
2. Run deterministic unbound-name scan over all top-level and nested function bodies (`ast.Name` in `ast.Load` context): build `known_top` from `builtins`, `{"True", "False", "None"}`, `extra_known_globals`, module imports (`Import`/`ImportFrom`), top-level `def`/`class`/assignments; walk each function collecting parameters, nested `def`/`class`, `Store`/`Del` targets, `ExceptHandler.name`, `Global`/`Nonlocal` into `local_bound`, skipping `AnnAssign` annotation-only expressions and resolving `Lambda` arguments separately. If any unbound names exist, return `(False, "unbound_name_gate", [f"NameError: unbound identifier(s) {', '.join(unbound_names)}"])`.
3. Run `run_structural_contract_gate(candidate_code, node_specs)`: verify every planned symbol exists (scoped inside `owner_class` for methods), exception symbols are `ast.ClassDef`, functions/methods have non-stub bodies (rejecting `pass`, ellipsis/docstring-only, `return None`, `return placeholder_*()`, `raise NotImplementedError`), methods accept `self`/`cls` unless `@staticmethod`, and positional arity `[c_min, c_max]` covers `[d_min, d_max]` unless `*args`/`**kwargs` is declared. If failing, return `(False, "structural_gate", struct_errs)`.
4. Run `run_oop_safety_gate(candidate_code, forbidden_super_nodes=..., check_duplicate_top_level=True, allowed_self_methods=..., target_method_name=..., skip_class_names=...)` (`[0_5_3_0_3]`). If failing, return `(False, "oop_safety_gate", oop_errs)`.
5. If `node` is provided and `direct_sub_nodes` is non-empty, call `check_composer_ast_delegation(candidate_code, node, direct_sub_nodes, assembled_deps_code)` (`[0_5_3_0_4]`). If a diagnostic string is returned, return `(False, "composer_delegation_gate", [deleg_err])`.
6. Otherwise return `(True, "STRUCTURAL_OOP_PASS", [])`.

## edge_cases_and_invariants

1. **Never Awards Behavioral Credit:** `STRUCTURAL_OOP_PASS` only certifies static AST, scope, OOP, arity, and delegation integrity; callers MUST keep `structural_only=True` until `execute_behavioral_cases` (`[0_5_3_0_7_1]`) runs real behavioral tests (`total_tests > 0`).
2. **Empty Candidate Input:** Empty or whitespace-only `candidate_code` fails at `structural_gate` with `Missing top-level symbol` diagnostics (never silently passes).
3. **Zero-LLM Guarantee:** Pure `ast` traversal (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Candidate code and `node_specs` dereferenced from `@rcg/...` by `IsolatedCodeRunner` (`[0_5_3_0_7]`).
- **Co-Nodes:** Delegates OOP checks to `run_oop_safety_gate` (`[0_5_3_0_3]`) and composer checks to `check_composer_ast_delegation` (`[0_5_3_0_4]`).
- **Downstream Dependents:** Failure diagnostics feed `BehavioralVerificationResult` (`[0_5_3_0_1]`) and `blame_and_verdict` (`[0_5_3_2]`).

## design

```yaml
inputs:
  - name: candidate_code
    type: str
    kind: positional_or_keyword
    description: "Python source string to verify statically."
  - name: node_specs
    type: "Sequence[Any]"
    kind: positional_or_keyword
    description: "Planned node specification objects or dicts defining expected symbol names, kinds, signatures, and inputs."
  - name: extra_known_globals
    type: "Sequence[str] | Set[str]"
    default: "()"
    kind: kw_only
    description: "Verified co-node and dependency symbol names allowed in function bodies."
  - name: forbidden_super_nodes
    type: "Sequence[str]"
    default: "()"
    kind: kw_only
    description: "Unbuilt super_node names whose direct invocation is forbidden as circular."
  - name: allowed_self_methods
    type: "Optional[Sequence[str]]"
    default: "None"
    kind: kw_only
    description: "Whitelist of valid self.<method> names for the enclosing class."
  - name: target_method_name
    type: "Optional[str]"
    default: "None"
    kind: kw_only
    description: "Optional focal method name scoping self.<method> validation."
  - name: skip_class_names
    type: "Sequence[str]"
    default: "()"
    kind: kw_only
    description: "Class names exempt from self.<method> inspection (e.g. component_class containers)."
  - name: node
    type: "Optional[Any]"
    default: "None"
    kind: kw_only
    description: "Optional focal composer node spec enabling composer AST delegation checks."
  - name: direct_sub_nodes
    type: "Sequence[Any]"
    default: "()"
    kind: kw_only
    description: "Direct sub_node specs expected to be invoked by a non-leaf composer node."
  - name: assembled_deps_code
    type: str
    default: '""'
    kind: kw_only
    description: "Assembled dependency source inspected for transitive co-node calls."
outputs:
  name: gate_outcome
  type: "Tuple[bool, str, List[str]]"
  description: "(ok, stage_tag, structural_errors) where stage_tag is 'STRUCTURAL_OOP_PASS' on pass and never grants behavioral credit."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.run_oop_safety_gate
    name: run_oop_safety_gate
    contract: "Tuple[bool, List[str]]"
    description: "Checks duplicate top-level defs, class lineage self.<attr> calls, and circular super_node calls."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.check_composer_ast_delegation
    name: check_composer_ast_delegation
    contract: "Optional[str]"
    description: "Verifies non-leaf composers invoke verified sub_node callables."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (`run_structural_gates`).
