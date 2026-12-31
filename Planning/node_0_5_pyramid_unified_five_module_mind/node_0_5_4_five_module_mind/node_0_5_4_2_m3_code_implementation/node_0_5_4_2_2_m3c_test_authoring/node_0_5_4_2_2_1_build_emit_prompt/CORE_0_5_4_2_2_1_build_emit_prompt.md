---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.build_emit_prompt
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: build_emit_prompt
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_2_m3c_test_authoring/node_0_5_4_2_2_1_build_emit_prompt/CORE_0_5_4_2_2_1_build_emit_prompt.md
super_node:
    name: m3c_test_authoring
    path: ../CORE_0_5_4_2_2_m3c_test_authoring.md
sub_nodes: []
---

# CORE 0_5_4_2_2_1 — build_emit_prompt

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.build_emit_prompt
- **level:** 5
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3c_test_authoring](../CORE_0_5_4_2_2_m3c_test_authoring.md)

## sub_nodes

*(none — leaf node)*

## definition

Constructs canonical plain-English `M3C` test-authoring prompts adhering to `V6`/`B3`/`E4b` purity: serializes target and `co-node` metadata with `description` payload keys (never raw internal jargon), attaches scoped section focus, worked examples, and forbidden-symbol isolation lists, and enforces `0` prohibited lossy-condensation directives or internal PlanPlan jargon.

## signature_and_data_shapes

```python
def build_emit_prompt(
    task_spec: str,
    target_node: Any,
    co_node_specs: Sequence[Any],
    *,
    worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
    forbidden_symbols: Sequence[str] = (),
    section_focus: str = "",
    slice_index: Optional[int] = None,
    total_slices: Optional[int] = None,
) -> str: ...
```

- **`t_info` Dict Shape:** `{"name": str, "kind": str, "signature": str, "inputs": list, "outputs": list, "dependencies": list, "description": str}` populated via `_spec_attr(target_node, ...)`.
- **`related` List Shape:** One dict per non-empty `co_node` carrying `{"name", "kind", "signature", "description"}`.
- **Canonical Output Directive:** Instructs the backend to write Python unit tests targeting only `target_name` (`target_sig`) inside a concise fenced block containing `5` to `8` short `IO_CASES` dicts and `1` to `2` compact `def test_*():` functions.

## rcg_reads_and_writes

- **Reads:** Consumes `target_node` and `co_node_specs` attributes already dereferenced from `[0_5_0]` (plus optional `worked_examples` extracted from `@rcg/input_analysis/data/*`). Does not read raw off-hub files or global `ETA`/budget ledgers.
- **Writes:** Pure deterministic string builder with zero side effects on `[0_5_0]` or disk; upstream caller `author_node_io_cases` supplies the returned prompt to `_apply_front_door` and `backend.generate`.

## algorithm_and_branching

1. Extract `name`, `kind`, `signature` (falling back to `contract_signature`), `inputs`, `outputs`, `dependencies`, and `description` from `target_node` via `_spec_attr`.
2. Build `related` JSON records for each `co-node` in `co_node_specs` that has a non-empty `name`, mapping any underlying specification text strictly onto the `"description"` key.
3. Clean `forbidden_symbols` into non-empty stripped strings (`forb`).
4. Assemble prompt sections conditionally:
   - Include `SPECIFICATION:` when `not is_internal_helper_node(target_node)` and `task_spec` is non-empty.
   - Include `SECTION FOCUS (k/N):` (or `SECTION FOCUS:`) when `section_focus.strip()` is non-empty.
   - Always include `TARGET:` JSON.
   - Include `RELATED ITEMS:` JSON when `related` is non-empty, `PROVIDED EXAMPLES:` JSON when `worked_examples` is non-empty, and a later-stage isolation notice when `forb` is non-empty.
5. Append the single-target direct-call constraint naming `target_name` (`target_sig`) and the `5..8` `IO_CASES` formatting directive, validate the resulting string with `rcg_ee.assert_lexical_purity`, and join sections with `\n\n`.

## edge_cases_and_invariants

- **Zero Prohibited Jargon & Prompt Canon:** Prompts MUST NEVER emit socio-familial terms (`FORBIDDEN_LEXICAL_RE`), internal PlanPlan scaffolding labels (`super_node`, `sub_node`, `co-node`, `Phase-4`, `Pass-2`), `"from __future__"`, or lossy-condensation directives (`summar*` tokens).
- **Internal Helper Guard:** When `is_internal_helper_node(target_node)` holds, raw `task_spec` is omitted so helper prompts stay anchored on `TARGET`, `RELATED ITEMS`, and `PROVIDED EXAMPLES` without whole-spec distraction.
- **No Unbuilt Later-Stage Calls:** Any symbol listed in `forbidden_symbols` is explicitly prohibited in the prompt so generated tests never import or invoke downstream unbuilt functions.

## design

```yaml
inputs:
  - name: task_spec
    type: str
    description: "Task specification text (included for non-internal-helper targets)."
  - name: target_node
    type: Any
    description: "Target callable node specification."
  - name: co_node_specs
    type: Sequence[Any]
    description: "Connected 1-hop co-node specifications formatted as RELATED ITEMS."
  - name: worked_examples
    type: Optional[Sequence[Dict[str, Any]]]
    default: "None"
    kw_only: true
    description: "Optional worked examples from @rcg/input_analysis/data/*."
  - name: forbidden_symbols
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Later-stage symbols that tests must not call or reference."
  - name: section_focus
    type: str
    default: '""'
    kw_only: true
    description: "Optional slice-scoped specification excerpt."
  - name: slice_index
    type: Optional[int]
    default: "None"
    kw_only: true
    description: "Zero-based slice index when authoring across multiple sections."
  - name: total_slices
    type: Optional[int]
    default: "None"
    kw_only: true
    description: "Total slice count for multi-section prompts."
outputs:
  name: emit_prompt
  type: str
  description: "Canonical plain-English test-authoring prompt string."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid.author_node_io_cases
    name: author_node_io_cases
    contract: "Passes build_emit_prompt output through front-door glossary injection before generation."
    description: "Primary caller generating IO_CASES slices."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3c_test_authoring.py` (`build_emit_prompt`; compat `M3CTestAuthorPyramid._build_emit_prompt`).
