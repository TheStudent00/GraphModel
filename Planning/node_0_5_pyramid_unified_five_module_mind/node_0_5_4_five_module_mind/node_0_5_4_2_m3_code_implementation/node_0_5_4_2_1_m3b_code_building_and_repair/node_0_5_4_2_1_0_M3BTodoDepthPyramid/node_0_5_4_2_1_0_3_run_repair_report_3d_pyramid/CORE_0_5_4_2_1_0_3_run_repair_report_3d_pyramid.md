---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.run_repair_report_3d_pyramid
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: run_repair_report_3d_pyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_1_m3b_code_building_and_repair/node_0_5_4_2_1_0_M3BTodoDepthPyramid/node_0_5_4_2_1_0_3_run_repair_report_3d_pyramid/CORE_0_5_4_2_1_0_3_run_repair_report_3d_pyramid.md
super_node:
    name: M3BTodoDepthPyramid
    path: ../CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_1_0_3 — run_repair_report_3d_pyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.run_repair_report_3d_pyramid
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M3BTodoDepthPyramid](../CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Turn-10 AST-Block Repair Report 3D Pyramid (`run_repair_report_3d_pyramid`, evolving `run_focal_line_3d_debug_pyramid`). Before allocating any 3D KV grid, invokes `detect_missing_symbol_short_circuit` to resolve simple missing-symbol or missing-import errors directly. On genuine logic/contract defects, invokes `group_target_body_ast_blocks` to scope 2D row headers strictly to the target callable's own AST body (`100%` line coverage while excluding already-verified preamble classes, cutting `mix_batch` calls by `~8`–`10x`), executes the canonical `V6`/`B3`/`E4b` 3D `(AST Block, RCG Evidence)` matrix with `O(log N)` upward folding and downward brief refinement, and produces a plain-English Repair Report separating local defects from invoked `sub_node` defects.

## signature_and_data_shapes

```python
def run_repair_report_3d_pyramid(
    self,
    node: OntologyNodeSpec | PlanPlanNodeSpec,
    buggy_code: str,
    evidence_items: Sequence[str],
    backend: Any,
    bridge: TwoRCGBridge,
    *,
    failure_report: str = "",
    known_symbols: Optional[Set[str]] = None,
    required_sub_nodes: Sequence[str] = (),
    grounding_latent_ids: Sequence[str] = (),
    forbidden_unbuilt_ancestors: Sequence[str] = (),
    repair_report_hook: Optional[Callable[..., str]] = None,
    max_blocks: Optional[int] = None,
    max_evidence_items: Optional[int] = None,
) -> Tuple[str, Dict[str, Any]]:
    ...
```
- Return tuple: `(repair_report_text, report_context)` where `report_context` contains `short_circuited` (`bool`), `short_circuit_fix`, `ast_blocks` (`List[Dict[str, Any]]`), `base_latent_id`, `global_apex_id`, `down_latent_ids`, `pyramid_gains`, `upward_levels`, `grid_pair_count`, and `implicated_sub_nodes`.

## rcg_reads_and_writes

- **Reads:** Collects `M4` counterexamples, `node.co_node_contracts`, and propagated `ActiveRCGCircuit.received_context` (`inherited_negatives`, `inherited_contracts`), scoring each evidence item with 7-axis certainty `attention_gain_v1` (`[0_5_0_3]`) and attaching front-door notes.
- **Writes:** Persists Repair Report text, block-level telemetry, and any implicated `sub_node` blame cues into `[0_5_0]` (`DeepStackEntry` + `WarmHeader` metadata) before returning to `rewrite_from_repair_report`.

## algorithm_and_branching

1. **Turn-10 Missing-Symbol Short-Circuit:** Call `detect_missing_symbol_short_circuit(buggy_code, failure_report=combined_failure_report, target_fn_name=effective_fn_name, known_symbols=known_symbols)`. If resolved cleanly, return immediately with `short_circuited=True` and `grid_pair_count=0`, avoiding 3D KV cost.
2. **On-Escalation Compound Simplification & Monolith Guard:** Enforce `len(src_lines) <= MAX_ISOLATED_NODE_LINES`; invoke `simplify_compound_lines_on_escalation(..., prior_failure_present=True)` if dense expressions exist.
3. **Turn-10 AST-Body Block Grouping (`~8`–`10x` Speedup):** Call `group_target_body_ast_blocks` to isolate ONLY the target callable's AST body (excluding already-verified preamble classes and docstrings) into logical contiguous blocks preserving `100%` line coverage.
4. **Shared-Prefix Encoding & `(AST Block, RCG Evidence)` 3D Mixing:** Encode numbered code once (`base_id`), encode block-focused delta headers (`clone_handles`), encode certainty-ranked evidence (`ev_handles`), run Level-0 2D `(Block_i, Ev_j)` `mix_batch` using `unified_down_instruction` (`B3` + `Conflict:` + `E4b`), collapse each block row + fold across rows in `O(log N)` levels via `unified_up_instruction` (`V6`) to `global_apex_id`, and refine block briefs downward via `unified_down_instruction`.
5. **Repair Report Generation & Blame Separation:** Generate the structured Repair Report asking explicitly whether the defect sits in the target callable's own logic or in a called `sub_node` helper, and extract `implicated_sub_nodes`.

## edge_cases_and_invariants

- **100% Body Line Coverage:** Every executable statement line inside the target callable belongs to at least one AST block row header; zero preamble class lines pollute the 2D matrix.
- **Zero Condensation / `PlanPlan` Jargon Leaks:** Every 3D `mix_batch` op uses canonical `V6`/`B3`/`E4b` wording.
- **Empty Target Body Fallback:** When a callable has zero executable body lines (e.g., stub), returns an explicit diagnostic report without crashing `O(log N)` folding.

## design

```yaml
inputs:
  - name: self
    type: M3BTodoDepthPyramid
    description: "Active M3B engine instance."
  - name: node
    type: "Union[OntologyNodeSpec, PlanPlanNodeSpec]"
    description: "Target node undergoing escalation repair."
  - name: buggy_code
    type: str
    description: "Current failing Python source for the node (<= 185 lines)."
  - name: evidence_items
    type: Sequence[str]
    description: "Failure witness strings dereferenced from M4 and ActiveRCGCircuit."
  - name: backend
    type: Any
    description: "48-layer KV backend."
  - name: bridge
    type: TwoRCGBridge
    description: "Central Active RCG Hub bridge."
  - name: failure_report
    type: str
    default: '""'
    kw_only: true
    description: "Combined M4 failure report text."
  - name: known_symbols
    type: Optional[Set[str]]
    default: "None"
    kw_only: true
    description: "Known co-node, sub_node, and stdlib symbols for short-circuit resolution."
  - name: required_sub_nodes
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Sub_node names expected to be delegated to by this node."
  - name: grounding_latent_ids
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Additional grounding KV handle IDs."
  - name: forbidden_unbuilt_ancestors
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Later-wave super_node names prohibited from premature calls."
  - name: repair_report_hook
    type: Optional[Callable[..., str]]
    default: "None"
    kw_only: true
    description: "Optional deterministic test hook overriding Repair Report generation."
  - name: max_blocks
    type: Optional[int]
    default: "None"
    kw_only: true
    description: "Optional cap on AST block rows."
  - name: max_evidence_items
    type: Optional[int]
    default: "None"
    kw_only: true
    description: "Optional cap on evidence columns."
outputs:
  name: repair_report_bundle
  type: "Tuple[str, Dict[str, Any]]"
  description: "Plain-English Repair Report (or short-circuit notice) plus 3D pyramid latent/blame context."
raises:
  - type: ValueError
    description: "Raised when buggy_code exceeds MAX_ISOLATED_NODE_LINES (185 lines)."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.detect_missing_symbol_short_circuit
    name: detect_missing_symbol_short_circuit
    contract: "Called first to bypass 3D escalation on simple missing-symbol or import mismatches."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.group_target_body_ast_blocks
    name: group_target_body_ast_blocks
    contract: "Scopes 2D row headers strictly to target callable AST blocks with 100% body line coverage."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.rewrite_from_repair_report
    name: rewrite_from_repair_report
    contract: "Consumes the emitted Repair Report and pyramid context to synthesize one coherent whole-node rewrite."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py` (`M3BTodoDepthPyramid.run_repair_report_3d_pyramid`).
