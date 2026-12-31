---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid._pass2_way_down
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: _pass2_way_down
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_0_m3a_architecture_planning/node_0_5_4_2_0_3_M3ATwoPassOntologyPyramid/node_0_5_4_2_0_3_2__pass2_way_down/CORE_0_5_4_2_0_3_2__pass2_way_down.md
super_node:
    name: M3ATwoPassOntologyPyramid
    path: ../CORE_0_5_4_2_0_3_M3ATwoPassOntologyPyramid.md
sub_nodes: []
---

# CORE 0_5_4_2_0_3_2 — _pass2_way_down

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid._pass2_way_down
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

Pass-2 downward ontology settling, OOP class encapsulation, `co-node` contract alignment, and Active `RCG` merge-pruning pass (`_pass2_way_down`). Receives the Pass-2 `cleanup_apex` handle from `_pass2_way_up`, executes a canonical `B3` downward settle mix (`_m3a_down_instruction`), decodes `merge_groups` and `shared_interfaces` YAML, folds redundant micro-helpers into cohesive `20`–`40`-line units without merging across distinct pipeline stages, enforces complete typed callable signatures, aligns producer/consumer `co-node` schemas, and deterministically prunes superseded merged `sub_nodes` from both the node registry and `ActiveRCGCircuit` while re-pointing surviving `depends_on` edges.

## signature_and_data_shapes

```python
def _pass2_way_down(
    self,
    *,
    root_id: str,
    draft_nodes: Dict[str, OntologyNodeSpec],
    cleanup_apex: str,
    req_syms: Sequence[str],
    stats: TwoPassExpansionStats,
) -> Tuple[Dict[str, OntologyNodeSpec], Dict[str, Dict[str, Any]]]:
    ...
```
- `root_id`: Root module node ID.
- `draft_nodes`: Deep-copied Pass-1 node registry entering Pass-2 settling.
- `cleanup_apex`: Latent KV handle emitted by `_pass2_way_up`.
- `req_syms`: Required top-level symbol names protected from accidental collapse or renaming.
- Return tuple: `(settled_nodes, conode_alignments)` where every surviving non-exception callable has a complete typed signature, `20`–`40`-line sizing on merged leaves, and reconciled `co_node_contracts`.

## rcg_reads_and_writes

- **Reads:** Uses `cleanup_apex` plus up to 6 draft latent handles in `m3a_pass2_settle_down` and front-door notes via `_apply_front_door_context`.
- **Writes & Deterministic Pruning:** Records `merge_groups` collapses (`keeper.estimated_lines` clamped to `[20, 40]`), removes every superseded `drop_id` from `nodes` AND from `self.rcg_circuit.headers` / edge adjacency inside `ActiveRCGCircuit` (`[0_5_0_2]`), and re-points every incoming/outgoing `depends_on` and `calls` `RCGConnector` edge targeting `drop_id` (or `drop.name`) onto `keeper_id`.

## algorithm_and_branching

1. **Downward Settle Mix & Boundary Decode:** Run `m3a_pass2_settle_down` via `_m3a_down_instruction`, format compact contract briefs (zero forbidden words) for every draft node, and generate `merge_groups` plus `shared_interfaces` YAML using `_PASS2_SETTLE_SYS`.
2. **Stage-Safe Merge Application:** Deep-copy `draft_nodes`. Apply explicit `merge_groups` via `_apply_merge_group`, partitioning candidates by `(super_node_id, pipeline_stage)` so distinct pipeline stages (e.g., tokenization vs. parsing vs. evaluation vs. validation) never merge, protecting multi-symbol `req_syms`, and preserving multi-stage `super_nodes` (`>= 2` sub_nodes).
3. **Active `RCG` Merge Pruning & Edge Re-Pointing:** For every `drop_id` folded into `keeper_id`, purge `drop_id` from `nodes`, `super_node.sub_node_ids`, `self.rcg_circuit.headers`, and stale circuit edges, re-pointing surviving `depends_on` and `co_node_contracts` references to `keeper_id` / `keeper.name`.
4. **Micro-Collapse, Re-Link, OOP & Contract Alignment:** Run `_deterministic_micro_collapse` (`< 12`-line same-stage helpers), `_relink_tree`, `collapse_single_subnode_wrappers`, `_disambiguate_colliding_helper_names`, `_apply_oop_class_encapsulation` (preserving shared dataclasses at module level while encapsulating private multi-helper groups into component classes + thin wrappers), and `_align_conode_contracts`.

## edge_cases_and_invariants

- **Zero Ghost Nested Nodes:** Superseded merged helpers cannot survive into `stage_03_m3a_plan.json`, `ActiveRCGCircuit`, or `RCG 1` folder trees.
- **Required Symbol Protection:** Two distinct `required_symbols` in the same `merge_group` abort that merge rather than erasing a mandated public entrypoint.
- **Complete Signatures & Exception Separation:** Exception classes keep `outputs = []`; non-exception callables preserve concrete signature annotations during `_align_conode_contracts`.

## design

```yaml
inputs:
  - name: self
    type: M3ATwoPassOntologyPyramid
    description: "Active M3A planner owning rcg_circuit and latent_backend."
  - name: root_id
    type: str
    kw_only: true
    description: "Root module identifier for address relinking and OOP encapsulation."
  - name: draft_nodes
    type: Dict[str, OntologyNodeSpec]
    kw_only: true
    description: "Pass-1 draft node registry."
  - name: cleanup_apex
    type: str
    kw_only: true
    description: "Pass-2 upward cleanup_apex KV handle."
  - name: req_syms
    type: Sequence[str]
    kw_only: true
    description: "Protected required specification symbol names."
  - name: stats
    type: TwoPassExpansionStats
    kw_only: true
    description: "Mutable expansion counters updated with merged counts and aligned co-node links."
outputs:
  name: settled_bundle
  type: "Tuple[Dict[str, OntologyNodeSpec], Dict[str, Dict[str, Any]]]"
  description: "Settled OntologyNodeSpec registry and reconciled producer->consumer co-node alignment map."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning._m3a_down_instruction
    name: _m3a_down_instruction
    contract: "Supplies canonical B3 downward settle instruction."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Receives deterministic pruning of merged sub_nodes and re-pointed depends_on edges."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3a_architecture_planning.py` (`M3ATwoPassOntologyPyramid._pass2_way_down`).
