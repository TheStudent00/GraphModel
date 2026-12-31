---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._normalize_subnode_entries
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: _normalize_subnode_entries
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_0_m3a_architecture_planning/node_0_5_4_2_0_2__normalize_subnode_entries/CORE_0_5_4_2_0_2__normalize_subnode_entries.md
super_node:
    name: m3a_architecture_planning
    path: ../CORE_0_5_4_2_0_m3a_architecture_planning.md
sub_nodes: []
---

# CORE 0_5_4_2_0_2 — _normalize_subnode_entries

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._normalize_subnode_entries
- **level:** 5
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3a_architecture_planning](../CORE_0_5_4_2_0_m3a_architecture_planning.md)

## sub_nodes

*(none — leaf node)*

## definition

Plain-English and legacy YAML normalization, callable-signature validation, and placeholder-leak gate for `M3A` planned component entries (`_normalize_subnode_entries`). Accepts raw decoded YAML dicts or lists from Pass-1/Pass-2 boundary calls, maps plain-English prompt keys (`parts`, `needs_subparts`, `description`, `shared_interfaces`, `needs_redesign`) alongside legacy aliases into canonical normalized dictionaries, validates complete non-empty typed parameter signatures, and filters copied placeholder artifacts. Under the active ban, PlanPlan emission assigns every resulting node its own folder-backed `CORE` instead of any unbacked leaf marker.

## signature_and_data_shapes

```python
def _normalize_subnode_entries(doc_or_list: Any) -> List[Dict[str, Any]]:
    ...
```
- `doc_or_list`: Either a raw `list` of candidate component dicts or a `dict` containing one of the accepted collection keys (`parts`, `sub_nodes`, `sub_node`, `subnodes`, `nodes`, `components`, `helpers`).
- Output item canonical keys:
  - `name` (`str`): Resolved from `name`, `node_name`, `symbol`, or `id` (stripped, non-empty).
  - `kind` (`str`): Lowercased from `kind`, `node_kind`, or `type` (default `"function"`).
  - `signature` (`str`): Resolved from `signature`, `def_signature`, or `contract_signature`; validated for concrete typed Python parameters rather than bare `(...)` ellipses.
  - `brief` / normalized description field (`str`): Resolved from `description` or `definition` (>= 6 substantive words).
  - `co_node_contracts` (`Dict[str, Any]`): Normalized via `_norm_conode_contracts` from `shared_interfaces`, `co_node_contracts`, or `conode_contracts`, rejecting leaked placeholder identifiers.
  - `is_dense` (`bool`): Derived from `is_dense` or `needs_subparts`.
  - `folder_backed` (`bool`): Always `True` at emission time under the active ban (every node gets a folder-backed `CORE`).

## rcg_reads_and_writes

- **Reads:** Operates purely on decoded YAML payloads produced at `M3A` external boundary decodes; optionally cross-checks placeholder tokens against active specification symbol sets.
- **Writes:** Returns sanitized canonical dicts consumed by `_extract_seed_entries`, `_attach_draft_children`, and `_expand_branch_pass1` before those components are registered into `ActiveRCGCircuit` (`[0_5_0_2]`) and `RCG 1`.

## algorithm_and_branching

1. **List Extraction:** If `doc_or_list` is already a `list`, bind it directly; if it is a `dict`, scan `("parts", "sub_nodes", "sub_node", "subnodes", "nodes", "components", "helpers")` in order and pick the first `list` value; otherwise return `[]`.
2. **Entry Filtering & Key Aliasing:** Skip non-dict items or entries whose resolved identifier across `name`/`node_name`/`symbol`/`id` is empty. Copy each valid dict and canonicalize `name`, `kind`, `signature`, `description` (rejecting short 2-word placeholders via `_is_placeholder_brief`), and `co_node_contracts`.
3. **Complete Signature Validation:** Flag entries whose `signature` contains `(...)`, lacks a `def ` / `class ` header, or omits typed inputs/outputs on non-exception callables so `_repair_incomplete_entries` can repair them.
4. **Placeholder-Leak Sanitization:** Strip or reject `shared_interfaces` entries or helper names matching known prompt-template placeholder stems (such as copied angle-bracket tokens or synthetic example tags) when absent from the specification.
5. **Folder-Backed Emission Alignment:** Record structural density (`is_dense` / `needs_subparts`) without emitting any banned inline-leaf flags; PlanPlan tree serialization assigns every node a folder-backed `CORE`.

## edge_cases_and_invariants

- **Non-Dict / Malformed Inputs:** Passing `None`, `int`, `str`, or a dict with non-list `parts` returns `[]` without raising.
- **Exception Signature Rule:** Entries with `kind == "exception"` or names ending in `Error`/`Exception` normalize cleanly with `class <Sym>(ValueError)` and empty outputs `[]`.
- **Zero Socio-Familial or Forbidden Wording:** Internal normalization never relies on socio-familial keys and never emits banned YAML keys.

## design

```yaml
inputs:
  - name: doc_or_list
    type: Any
    description: "Decoded YAML mapping or list of candidate component dicts from Pass-1/Pass-2 boundary output."
outputs:
  name: normalized_entries
  type: List[Dict[str, Any]]
  description: "Canonicalized component dicts with validated typed signatures, contracts, and leak-free interfaces."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid._expand_branch_pass1
    name: _expand_branch_pass1
    contract: "Consumes normalized entries from Pass-1 branch expansion and repairs incomplete signatures."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid.run_two_pass_planning
    name: run_two_pass_planning
    contract: "Uses normalized entries during top-level Pass-1 seeding and PlanPlan folder-backed emission."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py` (`_normalize_subnode_entries`).
