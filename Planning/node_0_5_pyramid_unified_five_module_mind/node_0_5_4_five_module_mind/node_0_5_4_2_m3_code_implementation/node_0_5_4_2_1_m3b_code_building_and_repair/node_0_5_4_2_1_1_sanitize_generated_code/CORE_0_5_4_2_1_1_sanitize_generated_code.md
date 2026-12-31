---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.sanitize_generated_code
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: sanitize_generated_code
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_1_m3b_code_building_and_repair/node_0_5_4_2_1_1_sanitize_generated_code/CORE_0_5_4_2_1_1_sanitize_generated_code.md
super_node:
    name: m3b_code_building_and_repair
    path: ../CORE_0_5_4_2_1_m3b_code_building_and_repair.md
sub_nodes: []
---

# CORE 0_5_4_2_1_1 — sanitize_generated_code

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.sanitize_generated_code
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

Deterministic post-generation Python sanitizer (`sanitize_generated_code`, unifying `_strip_code_fences`, `_strip_instruction_echo_lines`, `_prune_redefined_dependencies`, `_unwrap_method_from_owner_class`, `sync_todo_return_placeholders`, and `_restore_locked_def_header`). Strips markdown code fences, echoed `# INSTRUCTION:` lines, unwanted `from __future__ import annotations` pragmas, and redefined dependency shadows; unwraps OOP methods erroneously nested inside owner classes; restores locked signature headers when parameter layout drifted; and validates final syntax via `ast.parse`.

## signature_and_data_shapes

```python
def sanitize_generated_code(
    raw_code: str,
    target_name: str,
    *,
    locked_signature: str = "",
    forbidden_defs: Optional[Set[str]] = None,
    oop_role: str = "",
    oop_owner_class: str = "",
    allow_optional_extra_params: bool = False,
) -> Tuple[str, bool]:
    ...
```
- `raw_code`: Raw model output text.
- `target_name`: Expected top-level function, method, or class identifier.
- `locked_signature`: Settled `M3A` `def ...:` header used to check and restore parameter layout.
- `forbidden_defs`: Verified `co-node` / `sub_node` / dependency symbols that must not be shadowed.
- Return tuple: `(cleaned_code, ast_valid)`.

## rcg_reads_and_writes

- **Reads:** Pure deterministic AST/string transform over `raw_code` and `forbidden_defs` harvested from `ActiveRCGCircuit` 1-hop `co-nodes` and `direct_sub_nodes`.
- **Writes:** None directly; returns `(cleaned_code, ast_valid)` to `unfold_todo_depth_way_down` and `rewrite_from_repair_report` prior to Hub persistence.

## algorithm_and_branching

1. **Fence & Echo Stripping:** Extract the longest fenced Python block via `_strip_code_fences`, then drop any line whose stripped prefix starts with `# INSTRUCTION:` via `_strip_instruction_echo_lines`.
2. **Method Unwrapping (when `oop_role == "method"`):** If `target_name` is absent from top-level `_extract_defined_names` and wrapped inside `class <oop_owner_class>:`, dedent the method plus top-level stdlib imports via `_unwrap_method_from_owner_class`.
3. **Future-Pragma & Shadowed-Dependency Pruning:** Parse AST and drop every `ImportFrom(module="__future__")` statement plus any top-level `FunctionDef`/`AsyncFunctionDef`/`ClassDef` whose name is in `forbidden_defs` and != `target_name` (`_prune_redefined_dependencies`).
4. **ToDo Sync & Signature Lock:** Synchronize `ToDo` return placeholders (`sync_todo_return_placeholders`), verify `_signature_matches_locked`, and invoke `_restore_locked_def_header` when parameter names/order drifted (preserving optional body-referenced defaults like `strict: bool = True` when `allow_optional_extra_params=True`).
5. **Syntax Validation:** Run `ast.parse(cleaned_code)` to compute `ast_valid`.

## edge_cases_and_invariants

- **SyntaxError Fallback Preservation:** If pruning would break AST validity or produce empty text, safely retains the unpruned candidate and reports `ast_valid=False` rather than crashing.
- **Decorator Span Integrity:** When dropping a shadowed dependency definition, removes its decorator lines `min(d.lineno)` through `end_lineno` so dangling decorators never cause syntax errors.
- **Zero `from __future__` Leakage:** Guaranteed removal of `from __future__ import annotations` even inside unwrapped OOP methods.

## design

```yaml
inputs:
  - name: raw_code
    type: str
    description: "Raw generated text potentially containing markdown fences, echoes, or shadowed definitions."
  - name: target_name
    type: str
    description: "Expected target function, method, or class symbol name."
  - name: locked_signature
    type: str
    default: '""'
    kw_only: true
    description: "Locked M3A signature header enforced when parameter layout diverges."
  - name: forbidden_defs
    type: Optional[Set[str]]
    default: "None"
    kw_only: true
    description: "Dependency/co-node symbol names prohibited from redefinition."
  - name: oop_role
    type: str
    default: '""'
    kw_only: true
    description: "Optional OOP role ('method', 'thin_wrapper', etc.)."
  - name: oop_owner_class
    type: str
    default: '""'
    kw_only: true
    description: "Owner class name used when unwrapping accidentally nested methods."
  - name: allow_optional_extra_params
    type: bool
    default: "False"
    kw_only: true
    description: "When True, preserves optional defaulted parameters referenced by helper bodies."
outputs:
  name: sanitized_result
  type: "Tuple[str, bool]"
  description: "Tuple of (cleaned Python source code, ast_valid boolean)."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.unfold_todo_depth_way_down
    name: unfold_todo_depth_way_down
    contract: "Invokes sanitize_generated_code on Round-0 skeletons and unfolded ToDo implementations."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.rewrite_from_repair_report
    name: rewrite_from_repair_report
    contract: "Invokes sanitize_generated_code on Repair-Report whole-node rewrites before Hub commit."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py` (`sanitize_generated_code`).
