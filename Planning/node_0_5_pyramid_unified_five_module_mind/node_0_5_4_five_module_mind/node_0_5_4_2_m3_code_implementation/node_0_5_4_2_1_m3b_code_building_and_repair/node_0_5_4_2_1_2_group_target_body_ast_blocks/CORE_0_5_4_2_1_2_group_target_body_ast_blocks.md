---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.group_target_body_ast_blocks
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: group_target_body_ast_blocks
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_1_m3b_code_building_and_repair/node_0_5_4_2_1_2_group_target_body_ast_blocks/CORE_0_5_4_2_1_2_group_target_body_ast_blocks.md
super_node:
    name: m3b_code_building_and_repair
    path: ../CORE_0_5_4_2_1_m3b_code_building_and_repair.md
sub_nodes: []
---

# CORE 0_5_4_2_1_2 — group_target_body_ast_blocks

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.group_target_body_ast_blocks
- **level:** 5
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3b_code_building_and_repair](../CORE_0_5_4_2_1_m3b_code_building_and_repair.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministic Turn-10 AST-body block splitter for `M3B`'s 3D Repair Report Pyramid (`group_target_body_ast_blocks`). Locates ONLY the target callable's exact `FunctionDef` / `AsyncFunctionDef` AST node (excluding already-verified preamble classes, imports, and docstrings) and partitions its body statements into contiguous logical AST blocks, guaranteeing `100%` line coverage of the target callable body while cutting 3D `(AST Block, RCG Evidence)` `mix_batch` calls by `~8`–`10x` compared to line-by-line inspection.

## signature_and_data_shapes

```python
def group_target_body_ast_blocks(
    code_str: str,
    effective_fn_name: str,
    *,
    fallback_fn_name: str = "",
    owner_class: str = "",
    max_simple_group_lines: int = 5,
) -> List[Dict[str, Any]]:
    ...
```
- `code_str`: Module or snippet source containing preamble definitions plus the target callable.
- `effective_fn_name` / `fallback_fn_name` / `owner_class`: Disambiguation targets matching `_find_target_function_line_range`.
- `max_simple_group_lines`: Target cap for coalescing consecutive simple non-branch statements.
- Output block dict fields: `block_id` (`str`, e.g. `"B0"`), `start_line` (`int`), `end_line` (`int`), `line_numbers` (`List[int]`), `ast_kind` (`str`), `summary_tag` (`str`), and `source_lines` (`List[str]`).

## rcg_reads_and_writes

- **Reads:** Pure deterministic `ast.parse` analysis over `code_str`; reads no `ActiveRCGCircuit` state.
- **Writes:** None directly; emitted block descriptors become the exact 2D row headers encoded inside `run_repair_report_3d_pyramid` and stored in `report_context["ast_blocks"]`.

## algorithm_and_branching

1. **Target Callable Isolation:** Parse `code_str` with `ast.parse`. Locate the exact target callable preferring `class <owner_class>` method match first, then top-level `tree.body` match for `effective_fn_name` or `fallback_fn_name`, then `ast.walk` fallback—strictly ignoring verified preamble classes (`ValueError` exceptions, shared dataclasses) and module imports.
2. **Docstring Exclusion & Statement Extraction:** Skip a leading string-constant docstring expression (`body[0]`) if present, retaining every remaining executable statement in `target_fn.body`.
3. **Logical Contiguous Block Partitioning:** Iterate over body statements in source order:
   - Compound control-flow statements (`ast.If`, `ast.For`, `ast.AsyncFor`, `ast.While`, `ast.Try`, `ast.With`, `ast.Match`, nested `FunctionDef`) form dedicated logical blocks spanning `[stmt.lineno, stmt.end_lineno]` (or split into sub-blocks if a compound block exceeds `2 * max_simple_group_lines`).
   - Consecutive simple statements (`Assign`, `AnnAssign`, `AugAssign`, `Expr`, `Return`, `Raise`) are coalesced into a contiguous block until adding the next statement would exceed `max_simple_group_lines`.
4. **100% Line-Coverage Verification:** Assert that the union of `range(b["start_line"], b["end_line"] + 1)` across all returned blocks covers every non-blank, non-comment executable line inside the target callable's body.
5. **SyntaxError Fallback:** On unparseable `code_str`, chunk non-blank lines inside the inferred function range into contiguous `max_simple_group_lines`-sized line blocks so 3D diagnosis never crashes.

## edge_cases_and_invariants

- **Preamble Isolation Invariant:** Verified preamble classes defined above the target function NEVER appear in any returned block's `line_numbers`.
- **100% Executable Coverage Invariant:** No executable line in `target_fn.body` (excluding leading docstring) is ever dropped.
- **Single-Line Callable Support:** Single-line definitions (`def f(x): return x + 1`) emit a single block spanning that exact line.

## design

```yaml
inputs:
  - name: code_str
    type: str
    description: "Python source containing optional verified preamble definitions and the target callable."
  - name: effective_fn_name
    type: str
    description: "Primary function or method name to isolate."
  - name: fallback_fn_name
    type: str
    default: '""'
    kw_only: true
    description: "Fallback callable name if effective_fn_name is absent."
  - name: owner_class
    type: str
    default: '""'
    kw_only: true
    description: "Optional owner class name for scoping method lookup."
  - name: max_simple_group_lines
    type: int
    default: "5"
    kw_only: true
    description: "Maximum line span when coalescing consecutive simple statements."
outputs:
  name: ast_blocks
  type: List[Dict[str, Any]]
  description: "Ordered contiguous AST-block descriptors covering 100% of the target callable body."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.run_repair_report_3d_pyramid
    name: run_repair_report_3d_pyramid
    contract: "Encodes each AST block descriptor as one 2D row header in the 3D Repair Report matrix."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py` (`group_target_body_ast_blocks`).
