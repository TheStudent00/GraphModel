---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.simplify_compound_lines_on_escalation
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: simplify_compound_lines_on_escalation
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_1_m3b_code_building_and_repair/node_0_5_4_2_1_0_M3BTodoDepthPyramid/node_0_5_4_2_1_0_2_simplify_compound_lines_on_escalation/CORE_0_5_4_2_1_0_2_simplify_compound_lines_on_escalation.md
super_node:
    name: M3BTodoDepthPyramid
    path: ../CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_1_0_2 — simplify_compound_lines_on_escalation

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.simplify_compound_lines_on_escalation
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

Meet-in-the-middle On-Escalation Semantic Compound-Line Simplifier (`simplify_compound_lines_on_escalation`). Supersedes the retired unconditional Round-0 mechanical `atomic_line_normalizer` (`_step_k`/`_cond_k`/`_wcond_k`). Remains completely dormant (`0` LLM/AST rewrites) on passing Round-0 code, activating solely after Round-0 debugging failure or when an AST density probe flags chained/nested/golfed one-liners so ONLY those compound statements are unpacked into readable, semantically named intermediate steps prior to 3D Repair Report analysis.

## signature_and_data_shapes

```python
def simplify_compound_lines_on_escalation(
    self,
    code_str: str,
    backend: Any,
    *,
    target_fn_name: str,
    round_idx: int = 0,
    prior_failure_present: bool = False,
    target_latent_id: str = "",
) -> Tuple[str, bool, List[int]]:
    ...
```
- `code_str`: Candidate Python code for a single `node` (`<= 185` lines).
- `round_idx` / `prior_failure_present`: Escalation gate signals (`round_idx >= 1` or `prior_failure_present=True`).
- Return tuple: `(simplified_code, activated, simplified_linenos)` where `activated` is `False` and `code_str` is returned byte-identical whenever dormant or no compound statements cross `self.compound_density_threshold`.

## rcg_reads_and_writes

- **Reads:** Inspects `target_latent_id` and `code_str` AST density (counting nested calls, chained comprehensions/ternary expressions, and multi-operator subscripts per statement).
- **Writes:** Commits simplified statement revisions and provenance tag `escalation_simplified` into `ActiveRCGCircuit` (`[0_5_0_2]`) via `TwoRCGBridge` whenever activation modifies the code, ensuring downstream `run_repair_report_3d_pyramid` sees the unpacked `@rcg/...` snapshot.

## algorithm_and_branching

1. **Dormancy Gate:** If `round_idx == 0 and not prior_failure_present`, check AST compound density; if no statement exceeds `self.compound_density_threshold` (e.g., nested calls >= 3, multi-clause comprehensions, or nested ternaries), return `(code_str, False, [])` immediately with zero LLM calls.
2. **AST Compound-Line Localization:** Parse `code_str` and isolate the exact line spans of statements inside `target_fn_name` whose expression depth/call count exceeds `compound_density_threshold`, leaving simple assignments, imports, signatures, and docstrings untouched.
3. **Targeted Semantic Unpacking:** Prompt the backend (or deterministic AST fallback if backend is offline) in plain English to unpack ONLY the flagged compound lines into concise, semantically named local variables (never synthetic `_step_k` or `_cond_k` counters) preserving exact semantics and variable bindings.
4. **Safety & Equivalence Verification:** Parse the candidate rewrite with `ast.parse`, enforce `sanitize_generated_code` (preserving locked signature header and introducing zero new unbound names via `_find_newly_introduced_unbound_names`), and revert any line whose rewrite fails syntactic or binding checks.

## edge_cases_and_invariants

- **Zero Round-0 Overhead:** Passing Round-0 implementations incur `0` LLM calls and `0` AST mutations.
- **Zero Mechanical Counter Artifacts:** Output is rejected if it introduces `_step_k`, `_cond_k`, or `_wcond_k` synthetic names.
- **Selective Preservation:** Non-compound lines remain byte-identical so AST-block diffing isolates only the unpacked region.

## design

```yaml
inputs:
  - name: self
    type: M3BTodoDepthPyramid
    description: "Active M3B instance holding compound_density_threshold."
  - name: code_str
    type: str
    description: "Candidate Python source for the target node."
  - name: backend
    type: Any
    description: "48-layer KV backend used only when compound-line unpacking triggers."
  - name: target_fn_name
    type: str
    kw_only: true
    description: "Exact target callable name to inspect and preserve."
  - name: round_idx
    type: int
    default: "0"
    kw_only: true
    description: "Current repair round index (0 on initial Round-0 pass)."
  - name: prior_failure_present
    type: bool
    default: "False"
    kw_only: true
    description: "True when M4 verification reported a Round-0 failure."
  - name: target_latent_id
    type: str
    default: '""'
    kw_only: true
    description: "Optional KV handle grounding semantic variable naming."
outputs:
  name: simplified_bundle
  type: "Tuple[str, bool, List[int]]"
  description: "Tuple of (possibly simplified code, activation boolean, modified 1-indexed line numbers)."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.sanitize_generated_code
    name: sanitize_generated_code
    contract: "Validates syntax, strips pragmas/fences, and preserves locked signature headers on unpacked code."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.run_repair_report_3d_pyramid
    name: run_repair_report_3d_pyramid
    contract: "Consumes unpacked code when escalated to 3D AST-block diagnosis."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py` (`M3BTodoDepthPyramid.simplify_compound_lines_on_escalation`).
