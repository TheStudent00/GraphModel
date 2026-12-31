---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid._expand_branch_pass1
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: _expand_branch_pass1
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_0_m3a_architecture_planning/node_0_5_4_2_0_3_M3ATwoPassOntologyPyramid/node_0_5_4_2_0_3_1__expand_branch_pass1/CORE_0_5_4_2_0_3_1__expand_branch_pass1.md
super_node:
    name: M3ATwoPassOntologyPyramid
    path: ../CORE_0_5_4_2_0_3_M3ATwoPassOntologyPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_0_3_1 — _expand_branch_pass1

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid._expand_branch_pass1
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M3ATwoPassOntologyPyramid](../CORE_0_5_4_2_0_3_M3ATwoPassOntologyPyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Pass-1 branch decomposition and Turn-10 `co-node`/`super_node` connector deduplicator (`_expand_branch_pass1`). Aligns a single candidate `OntologyNodeSpec` to its top-`k` `M1` section handles, computes `4D` `attention_gain_v1` weights over the target and its `co-nodes`, executes a scoped `_m3a_down_instruction` mix and plain-English YAML boundary decode, validates complete signatures via `_normalize_subnode_entries`, and enforces the Turn-10 fix: any proposed `sub_node` whose symbol matches an existing top-level `co-node` or enclosing `super_node` is deterministically dropped and converted into a typed `depends_on` `RCGConnector` edge inside `ActiveRCGCircuit`.

## signature_and_data_shapes

```python
def _expand_branch_pass1(
    self,
    node: OntologyNodeSpec,
    draft_nodes: Dict[str, OntologyNodeSpec],
    m1: M1FallbackPyramid,
    stats: TwoPassExpansionStats,
    *,
    is_subpyramid: bool,
) -> List[Dict[str, Any]]:
    ...
```
- `node`: Target `OntologyNodeSpec` being decomposed.
- `draft_nodes`: Current Pass-1 node registry keyed by `node_id` (used to detect existing top-level `co-nodes` and trace enclosing `super_nodes`).
- `m1`: Normalized `M1` section handle container (`apex_handle`, `section_handles`, `handle_sigs`).
- `stats`: Mutable `TwoPassExpansionStats` counter incremented for `latent_mix_calls` and `external_boundary_decodes`.
- Return value: Filtered, signature-repaired list of genuine non-duplicate `sub_node` entry dicts.

## rcg_reads_and_writes

- **Reads:** Queries `draft_nodes` for top-level `co-node` names and walks `node.super_node_id` upward to collect enclosing `super_node` symbols; pulls `M1` aligned handles via `_align_m1_sections`, `ActiveRCGCircuit.received_context`, and `compute_kv_attention_gains` (`[0_5_0_3]`) over `WarmHeader`s.
- **Writes (Turn-10 Connector Emission):** Whenever a proposed `sub_node` matches an existing top-level `co-node` or enclosing `super_node`, adds that target ID to `node.dependencies` and emits a typed `("depends_on")` `RCGConnector` edge (`node.node_id -> target_node_id`) inside `self.rcg_circuit` (`[0_5_0_2]`) instead of creating a duplicate or composite-renamed `sub_node`.

## algorithm_and_branching

1. **M1 Alignment & `4D` Gain Computation:** Call `self._align_m1_sections(node, m1, top_k=3)`, build `WarmHeader`s for `node` (`certainty=0.75`), `node.co_node_ids` (`0.60`), and `aligned_handles` (`0.85`), and compute `compute_kv_attention_gains`.
2. **Scoped Downward Mix & Boundary Decode:** Run `m3a_pass1_subpyramid_down` (or `global_down`) using `_m3a_down_instruction`, attach front-door context (`_apply_front_door_context`, excluding `node.node_id`), and generate plain-English YAML with `_PASS1_BOUNDARY_SYS`.
3. **Turn-10 Deduplication & Edge Rewriting:** Normalize returned `parts` via `_normalize_subnode_entries`. Collect `enclosing_names` by walking `super_node_id` upward plus `top_level_conode_names` from `draft_nodes` (level-1 entries excluding `node`). For each candidate `sub_node`:
   - If `cand_name_lower` matches `node.name.lower()`, drop self-recursive entry.
   - If `cand_name_lower` matches an existing top-level `co-node` or enclosing `super_node`, drop the redundant `sub_node` entry (never composite-renaming it into `<owner>_<co_node>`), record dependency on the existing node, and call `self.rcg_circuit.add_edge(node.node_id, existing_id, "depends_on")`.
4. **Contract Repair:** If any surviving entry fails `_validate_entry_contract` (e.g., missing typed parameters or 2-word brief), invoke `_repair_incomplete_entries` once with `spec_text`.

## edge_cases_and_invariants

- **No Composite Aliasing of `co-nodes`:** Dropping matching proposals into `depends_on` connectors prevents `_disambiguate_colliding_helper_names` from inventing composite names like `<owner>_helper` that break required top-level symbols and tests.
- **Leaf Early-Exit:** When `needs_subparts: false` and `raw_subs` is empty outside a level-1 dense sub-pyramid root, stops recursion cleanly without fabricating artificial helpers.
- **Cycle Safety:** Rejecting self-matching and enclosing `super_node` names prevents cyclic `sub_node_of` trees.

## design

```yaml
inputs:
  - name: self
    type: M3ATwoPassOntologyPyramid
    description: "Active M3A planner owning rcg_circuit and latent_backend."
  - name: node
    type: OntologyNodeSpec
    description: "Target component node whose local branch is being decomposed."
  - name: draft_nodes
    type: Dict[str, OntologyNodeSpec]
    description: "Current Pass-1 node registry used to detect top-level co-nodes and enclosing super_nodes."
  - name: m1
    type: M1FallbackPyramid
    description: "Normalized M1 section handle store."
  - name: stats
    type: TwoPassExpansionStats
    description: "Mutable Pass-1 telemetry counter."
  - name: is_subpyramid
    type: bool
    kw_only: true
    description: "True when invoked inside an isolated dense sub-pyramid expansion."
outputs:
  name: filtered_subnodes
  type: List[Dict[str, Any]]
  description: "Deduplicated, signature-validated Pass-1 sub_node entry dictionaries."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._m3a_down_instruction
    name: _m3a_down_instruction
    contract: "Supplies canonical B3 downward mix instruction for branch brief update."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._normalize_subnode_entries
    name: _normalize_subnode_entries
    contract: "Normalizes plain-English YAML parts before Turn-10 connector deduplication."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Receives typed depends_on RCGConnector edges emitted for deduplicated co-node/super_node matches."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py` (`M3ATwoPassOntologyPyramid._expand_branch_pass1`).
