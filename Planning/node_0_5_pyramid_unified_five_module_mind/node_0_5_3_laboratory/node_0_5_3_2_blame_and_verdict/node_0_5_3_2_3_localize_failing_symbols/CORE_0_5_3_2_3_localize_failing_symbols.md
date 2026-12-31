---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.localize_failing_symbols
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: localize_failing_symbols
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_2_blame_and_verdict/node_0_5_3_2_3_localize_failing_symbols/CORE_0_5_3_2_3_localize_failing_symbols.md
super_node:
    name: blame_and_verdict
    path: ../CORE_0_5_3_2_blame_and_verdict.md
sub_nodes: []
---

# CORE 0_5_3_2_3 — localize_failing_symbols

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.localize_failing_symbols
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

Five-tier upstream-first zero-LLM fault localizer (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`; compat `m4_lab_toolset.localize_failing_symbols` + `per_node_lab_verifier.select_repair_target_respecting_shield`). Prioritizes non-exception failing callable symbols from `FAIL t<NN>_<slug>:` test prefixes, runtime traceback frames, report word-boundary mentions, and worked-example coverage, while shielding verified passing nodes from destructive rewrites (`m4_llm_calls == 0`).

## rcg_reads_and_writes

- **Reads:** Inspects candidate Python source (`code`), `code_runner` failure reports (`raw_report`), `candidate_symbols`, `worked_examples_map`, and prior `node_outcomes` (`passed`, `certainty_u`) dereferenced from `ActiveRCGCircuit` (`[0_5_0_2]`).
- **Writes:** Performs no direct graph writes; returns ordered implicated symbol names and shield-safe target `node_id` selection consumed by `VerdictAndBlameRouter.route_implicated_subnode_blame` (`[0_5_3_2_4_1]`) to write `@rcg/lab/blame/...` nodes and `blames_sub_node` edges.

## algorithm_and_logic

1. Signature: `localize_failing_symbols(code: str, raw_report: str, candidate_symbols: Sequence[str], worked_examples_map: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None, *, node_outcomes: Optional[Dict[str, Any]] = None, ordered_ids: Sequence[str] = (), nodes_by_id: Optional[Dict[str, Any]] = None) -> List[str]`, paired with helper `select_repair_target_respecting_shield(...) -> Optional[str]`.
2. Partition `candidate_symbols` plus non-placeholder `ast.FunctionDef`/`AsyncFunctionDef` names extracted from `ast.parse(code or "")` through `exclude_exception_class_symbols` (`[0_5_3_2_1]`), yielding deduplicated `non_exc_candidates` and `excluded_exception_symbols`.
3. Define `_is_verified_shielded(sym)` / `_is_verified_shielded_node(nid, sym)`: when `prior` outcome exists with `prior.passed is True` and (`float(prior.certainty_u) >= 0.99` or neither `f"in {sym}"` nor `f"{sym}("` appears in `raw_report`), mark that node shielded.
4. Build `prioritized: List[str]` across five strictly ordered tiers (skipping `excluded_exception_symbols`, duplicates, and verified-shielded symbols):
   - **Tier 1 (Upstream-First Failing Test Slug Token Overlap):** Scan lines matching `^\s*FAIL\s+t\d+_([A-Za-z0-9_]+)\s*:`; extract lowercase underscore tokens with `len(tok) >= 4`, and push `non_exc_candidates` sharing at least one `len >= 4` token.
   - **Tier 2 (Exact Runtime Traceback Frames):** Extract frame function names matching `->\s*in\s+([A-Za-z_][A-Za-z0-9_]*)\s+line\s+\d+` and `File\s+"[^"]+",\s*line\s+\d+,\s*in\s+([A-Za-z_][A-Za-z0-9_]*)`, excluding `t\d+_*` test functions, and push matching `non_exc_candidates`.
   - **Tier 3 (Explicit Word-Boundary Mentions):** Push `non_exc_candidates` matched by `\b<sym>\b` in `raw_report`.
   - **Tier 4 (Worked-Example Coverage):** Push `non_exc_candidates` having non-empty entries in `worked_examples_map`.
   - **Tier 5 (Non-Exception Fallback):** Append any remaining `non_exc_candidates` (never an exception class).
5. When `ordered_ids` and `nodes_by_id` are supplied, `select_repair_target_respecting_shield` walks untried non-shielded implicated nodes first, then untried non-shielded non-exception failing/untested nodes, then remaining non-shielded implicated or reverse-order failing nodes, returning `None` if every candidate is verified-shielded.

## edge_cases_and_invariants

- **Absolute Exception Exclusion:** Exception classes classified by `exclude_exception_class_symbols` (`[0_5_3_2_1]`) MUST never appear in `prioritized` or be returned by `select_repair_target_respecting_shield`.
- **Verified-Node Shield Invariant:** A node with `prior.passed is True` and (`certainty_u >= 0.99` or neither `in <sym>` nor `<sym>(` present in `raw_report`) MUST never be selected for destructive rewrite; if all candidates are shielded, `select_repair_target_respecting_shield` returns `None`.
- **Short-Token Noise Prevention:** Tier 1 ignores tokens shorter than 4 characters so generic words like `get`, `run`, or `id` do not misattribute blame.
- **Test-Frame Filtering:** Tier 2 ignores `t<NN>_*` synthetic test harness frames so blame points to implementation callables rather than test wrappers.
- **Zero-LLM Guarantee:** Pure AST and regex/set localization (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Consumes failure reports and tracebacks from `code_runner` (`[0_5_3_0]`) and exception filtering from `exclude_exception_class_symbols` (`[0_5_3_2_1]`).
- **Co-Nodes:** Feeds ranked fault symbols and shield decisions directly into `VerdictAndBlameRouter.route_implicated_subnode_blame` (`[0_5_3_2_4_1]`).
- **Downstream Dependents:** Guides targeted `sub_node` repair routing in `M4LaboratoryVerificationModule` (`[0_5_4_3]`) and `laboratory_liaison` (`[0_5_4_1_2]`).

## design

```yaml
inputs:
  - name: code
    type: str
    description: Candidate assembled or isolated Python source code.
  - name: raw_report
    type: str
    description: Execution failure report containing FAIL lines and runtime tracebacks.
  - name: candidate_symbols
    type: Sequence[str]
    description: Candidate symbol names eligible for fault localization.
  - name: worked_examples_map
    type: Optional[Dict[str, Sequence[Dict[str, Any]]]]
    default: null
    description: Mapping from symbol name to extracted M1 or M4 worked examples.
  - name: node_outcomes
    type: Optional[Dict[str, Any]]
    default: null
    kw_only: true
    kind: kw_only
    description: Prior verification outcomes per node_id used to enforce verified-node shielding.
  - name: ordered_ids
    type: Sequence[str]
    default: ()
    kw_only: true
    kind: kw_only
    description: Topological node IDs used when selecting a shield-safe repair target.
  - name: nodes_by_id
    type: Optional[Dict[str, Any]]
    default: null
    kw_only: true
    kind: kw_only
    description: Mapping from node_id to node specification metadata.
outputs:
  name: prioritized_symbols
  type: List[str]
  description: Ordered list of non-exception, non-shielded fault candidate symbol names.
raises: []
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.exclude_exception_class_symbols
    name: exclude_exception_class_symbols
    contract: exclude_exception_class_symbols
    description: Filters exception classes out of candidate_symbols and AST-discovered symbols.
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.route_implicated_subnode_blame
    name: route_implicated_subnode_blame
    contract: route_implicated_subnode_blame
    description: Consumes prioritized_symbols to write @rcg/lab/blame/... nodes and blames_sub_node connectors.
```

Phase B target: `Research/pyramid_graph_model/laboratory/blame_and_verdict.py` (compat: `Research/pyramid_graph_model/per_node_lab_verifier.py`, `Research/proto_graph_model/m4_lab_toolset.py`).
