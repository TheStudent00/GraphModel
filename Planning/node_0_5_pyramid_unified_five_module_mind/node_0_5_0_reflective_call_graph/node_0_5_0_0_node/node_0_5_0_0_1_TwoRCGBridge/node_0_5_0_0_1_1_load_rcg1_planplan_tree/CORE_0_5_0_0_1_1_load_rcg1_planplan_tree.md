---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.load_rcg1_planplan_tree
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: load_rcg1_planplan_tree
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/node_0_5_0_0_1_1_load_rcg1_planplan_tree/CORE_0_5_0_0_1_1_load_rcg1_planplan_tree.md
super_node:
    name: TwoRCGBridge
    path: ../CORE_0_5_0_0_1_TwoRCGBridge.md
sub_nodes: []
---

# CORE 0_5_0_0_1_1 — load_rcg1_planplan_tree

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.load_rcg1_planplan_tree
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [TwoRCGBridge](../CORE_0_5_0_0_1_TwoRCGBridge.md)

## sub_nodes

*(none — leaf node)*

## definition

Reconstructs a `Dict[str, PlanPlanNodeSpec]` map from an on-disk `RCG 1` `PlanPlan` archive under `self.archive_root / plan_subdir` by parsing every `CORE_*.md` via `_parse_simple_frontmatter` (zero PyYAML dependency) and hydrating structured epistemic fields from `.rcg1_<plan_subdir>_sidecar.json`.

## rcg_reads_and_writes

- **Reads:** `self._sidecar_path(plan_subdir)` (`JSON` map of `nodes` if present) and all `sorted(plan_dir.rglob('CORE_*.md'))` files under `self.archive_root / plan_subdir`.
- **Writes:** None (pure read-only reconstruction into in-memory `Dict[str, PlanPlanNodeSpec]`).

## algorithm_and_branching

1. **Sidecar Hydration:** If `self._sidecar_path(plan_subdir).exists()`, parse JSON and extract `sc_nodes = dict(sidecar_raw.get('nodes') or {})`; else `{}`.
2. **Frontmatter & Body Scan:** Iterate over `sorted(plan_dir.rglob('CORE_*.md'))`. For each file, invoke `_parse_simple_frontmatter(raw_text)` which splits on `---` delimiters, parses scalar `int`/`bool`/`null`/quoted strings and 2-space indented dicts or `- ` list-of-dicts into `(fields, body)`.
3. **Field Merging:** Skip files missing `fields['id']`. Pull sidecar dict `sc = sc_nodes.get(nid, {})`. Extract `definition` from `sc.get('definition')` or regex fallback `r'(?ms)^## definition\s+(.+?)(?:\n## |\Z)'` on `body`. Resolve `name` from `fields['node']['name']` (fallback `nid.split('.')[-1]`).
4. **Sub-Node & Legacy Migration:** Prefer `sc.get('sub_node_ids')` when non-empty; otherwise synthesize `f'{nid}.{sname}'` from `fields['sub_nodes']`. Hydrate `has_core = bool(sc.get('has_core', not sc.get('in_file', False)))` (migrating legacy `in_file: true` inline records if reading a pre-ban archive) and construct `PlanPlanNodeSpec` with `certainty_u` (default `0.65`), `verified_rung0` (default `False`), `co_node_ids`, `callable_profiles`, `partial_sub_nodes`, `negative_constraints`, `diagnoses`, and `lab_verdicts`.

## edge_cases_and_invariants

- **Zero External YAML Dependency:** `_parse_simple_frontmatter` uses pure Python string parsing so loading works in minimal sandbox environments without PyYAML.
- **Sidecar-Optional Resilience:** If `.rcg1_<plan_subdir>_sidecar.json` is absent, falls back cleanly to frontmatter + `## definition` markdown extraction with default epistemic fields.
- **Round-Trip Fidelity:** Writing via `write_rcg1_planplan_tree` and loading via `load_rcg1_planplan_tree` preserves every `node_id`, `super_node_id`, `sub_node_ids`, `co_node_ids`, `certainty_u`, `verified_rung0`, and constraint list.

## design

```yaml
inputs:
  - name: plan_subdir
    type: str
    default: "Planning"
    kind: positional_or_keyword
    description: "Subdirectory under archive_root holding the RCG 1 tree."
outputs:
  name: loaded
  type: Dict[str, PlanPlanNodeSpec]
  description: "Mapping from node_id to reconstructed PlanPlanNodeSpec objects."
raises:
  - type: json.JSONDecodeError
    description: "Raised if an existing .rcg1_<plan_subdir>_sidecar.json file is corrupted."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.write_rcg1_planplan_tree
    name: write_rcg1_planplan_tree
    contract: "Producer of the CORE files and sidecar consumed by load_rcg1_planplan_tree."
```

```python
def load_rcg1_planplan_tree(self, plan_subdir: str = "Planning") -> Dict[str, PlanPlanNodeSpec]: ...
def _parse_simple_frontmatter(raw_text: str) -> Tuple[Dict[str, Any], str]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
