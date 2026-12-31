---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.exclude_exception_class_symbols
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: exclude_exception_class_symbols
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_2_blame_and_verdict/node_0_5_3_2_1_exclude_exception_class_symbols/CORE_0_5_3_2_1_exclude_exception_class_symbols.md
super_node:
    name: blame_and_verdict
    path: ../CORE_0_5_3_2_blame_and_verdict.md
sub_nodes: []
---

# CORE 0_5_3_2_1 — exclude_exception_class_symbols

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.exclude_exception_class_symbols
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [blame_and_verdict](../CORE_0_5_3_2_blame_and_verdict.md)

## sub_nodes

*(none yet)*

## definition

Zero-LLM AST, base-class, and naming-convention classifier (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) mirroring `_is_exception_class_symbol` from `m4_lab_toolset.py`. Exposes both the single-symbol predicate `is_exception_class_symbol(code: str, sym: str) -> bool` and the batch filter `exclude_exception_class_symbols(code: str, symbols: Sequence[str]) -> Tuple[List[str], Set[str]]` returning `(behavioral_symbols, excluded_exception_symbols)` so exception classes are never misclassified as unexecuted behavioral helpers, never targeted for behavioral fault localization, and never placed in `StratifiedMaxSAT` retraction sets.

## rcg_reads_and_writes

- **Reads:** Inspects candidate Python source strings (`code`) and symbol queues (`symbols`) dereferenced from `ActiveRCGCircuit` (`[0_5_0_2]`) without mutating any graph node or running any LLM call (`m4_llm_calls == 0`).
- **Writes:** Produces no direct `RCG` writes; supplies the `excluded_exception_symbols` set used by `classify_structural_vs_behavioral_tier` (`[0_5_3_2_2]`), `localize_failing_symbols` (`[0_5_3_2_3]`), and `VerdictAndBlameRouter` (`[0_5_3_2_4]`) to avoid writing false retraction or blame edges onto exception nodes.

## algorithm_and_logic

1. Define the constant base set `_EXC_BASES = {"Exception", "BaseException", "ValueError", "TypeError", "RuntimeError", "KeyError", "IndexError", "LookupError", "ArithmeticError", "OSError", "SyntaxError", "AssertionError"}`.
2. Implement `is_exception_class_symbol(code: str, sym: str) -> bool`:
   - Return `False` immediately if `sym` is empty after stripping whitespace.
   - Attempt `ast.parse(code or "")`, catching `SyntaxError` by falling back to `tree = None`.
   - When `tree` is parsed, scan `tree.body` (and module-level definitions):
     - If `isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))` and `node.name == sym`, return `False` unconditionally (functions are never exception classes even if oddly named).
     - If `isinstance(node, ast.ClassDef)` and `node.name == sym`:
       - Extract base name `bname` for each base in `node.bases` (`base.id` for `ast.Name`, `base.attr` for `ast.Attribute`). Return `True` if `bname in _EXC_BASES` or `bname.endswith(("Error", "Exception"))`.
       - Otherwise compute `non_doc` statements in `node.body` by excluding string-literal `ast.Expr(ast.Constant(str))` docstrings; if `sym.endswith(("Error", "Exception"))` and (`not non_doc` or `all(isinstance(s, ast.Pass) for s in non_doc)`), return `True`.
       - Otherwise return `False`.
   - If `tree is None` or `sym` is absent from `tree.body`, return `bool(sym[0].isupper() and sym.endswith(("Error", "Exception")))`.
3. Implement `exclude_exception_class_symbols(code: str, symbols: Sequence[str]) -> Tuple[List[str], Set[str]]`:
   - Parse `code` once (or reuse the parsed AST) and iterate `symbols` in original order, deduplicating non-empty names while preserving insertion order.
   - Route symbols where `is_exception_class_symbol(code, sym)` is `True` into `excluded_exception_symbols: Set[str]`, and all remaining symbols into `behavioral_symbols: List[str]`.
   - Return `(behavioral_symbols, excluded_exception_symbols)`.

## edge_cases_and_invariants

- **SyntaxError Fallback:** Unparseable draft code never crashes verification; `is_exception_class_symbol` falls back deterministically to PascalCase + `*Error`/`*Exception` suffix matching.
- **Function Rejection:** `ast.FunctionDef` and `ast.AsyncFunctionDef` symbols always return `False`, even if their names end with `Error` or `Exception`.
- **Non-Exception Behavioral Classes:** Regular classes with methods and non-exception bases (for example `class Validator:`) return `False` and remain in `behavioral_symbols`.
- **Queue Purity & Order Preservation:** `exclude_exception_class_symbols` preserves the exact input order of `behavioral_symbols` while guaranteeing exception classes never enter behavioral helper verification queues, fault targets, or `StratifiedMaxSAT` retraction sets.
- **Zero-LLM Guarantee:** Pure Python `ast` inspection with `m4_llm_calls == 0`.

## co_node_boundaries

- **Upstream Premises:** Consumes candidate source code and symbol lists from `code_runner` (`[0_5_3_0]`) and `m4_laboratory_verification` (`[0_5_4_3]`).
- **Co-Nodes:** Feeds clean `behavioral_symbols` and `excluded_exception_symbols` into `classify_structural_vs_behavioral_tier` (`[0_5_3_2_2]`), `localize_failing_symbols` (`[0_5_3_2_3]`), and `VerdictAndBlameRouter` (`[0_5_3_2_4]`).
- **Downstream Dependents:** Prevents `belief_revision` (`[0_5_0_4]`) from retracting valid exception definitions during `StratifiedMaxSAT` solving.

## design

```yaml
inputs:
  - name: code
    type: str
    description: Candidate Python module or snippet source code to inspect via AST.
  - name: symbols
    type: Sequence[str]
    description: Ordered sequence of candidate symbol names to partition.
outputs:
  name: partitioned_symbols
  type: Tuple[List[str], Set[str]]
  description: Pair (behavioral_symbols, excluded_exception_symbols) preserving behavioral symbol order.
raises: []
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.classify_structural_vs_behavioral_tier
    name: classify_structural_vs_behavioral_tier
    contract: classify_structural_vs_behavioral_tier
    description: Routes excluded exception symbols to exception_structural_pass instead of structural_only behavioral penalties.
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.localize_failing_symbols
    name: localize_failing_symbols
    contract: localize_failing_symbols
    description: Filters excluded exception classes out of all 5 fault-localization priority tiers.
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
    name: belief_revision
    contract: revise_stratified_beliefs
    description: Ensures excluded exception classes are never placed in StratifiedMaxSAT retraction sets.
```

Phase B target: `Research/pyramid_graph_model/laboratory/blame_and_verdict.py` (compat: `Research/pyramid_graph_model/m4_lab_toolset.py`).
