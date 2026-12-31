---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector._build_default_archetypes
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: _build_default_archetypes
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_4__build_default_archetypes/CORE_0_5_0_1_4__build_default_archetypes.md
super_node:
    name: connector
    path: ../CORE_0_5_0_1_connector.md
sub_nodes: []
---

# CORE 0_5_0_1_4 — _build_default_archetypes

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector._build_default_archetypes
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [connector](../CORE_0_5_0_1_connector.md)

## sub_nodes

*(none — leaf node)*

## definition

Factory function returning the canonical list of built-in `RCGConnector` archetypes for the `Reflective Call Graph` (`guards_reachability_of`, `shadows_reachability_of`, `defines_to_uses_var`, `produces_input_for_conode`, `overrides_local_scope_of`, `missing_delegation_to`, `falsifies_candidate`, `verifies_contract`, `sub_node_of`, `fault_converges_on`), extensible in Phase B for `specifies`, `data_for`, `depends_on`, `shared_interface`, `m3b_vs_m3c_conflict`, `blames_sub_node`, and `falsified_by`.

## rcg_reads_and_writes

- **Reads:** Static archetype specification table `(slug, edge_type, semantic_rule, transformation_contract, default_source_kind, base_certainty_profile, default_gain)`.
- **Writes:** Instantiates `List[RCGConnector]` with `ConnectorOperatorHook(mode='scalar_gain', default_gain=gain)`.

## algorithm_and_branching

1. Define the canonical `specs` table mapping each `archetype_slug` to its `circuit_edge_type` in `VALID_EDGE_TYPES`, `semantic_rule`, `transformation_contract`, `default_source_kind`, `base_certainty_profile` (`direct_u`, `assoc_hop_decay`, `scope_mode`, `polarity_tier`, and flags like `is_spec_locked`, `solver_refuted`, `verified_rung0`, `is_solver_proven`, `is_exhaustive_proof`), and `default_gain`.
2. Construct one `RCGConnector(connector_id=f'@rcg/connector/{slug}', ...)` per entry and return the list.

## edge_cases_and_invariants

- **Archetype Gain Calibration:** `overrides_local_scope_of` uses `default_gain=0.25` (suppressing overridden priors), `verifies_contract` uses `1.2`, `fault_converges_on` uses `1.1`, and all others default to `1.0`.
- **Unique Slug Invariant:** Every returned `RCGConnector.connector_id` is unique and starts with `@rcg/connector/`.

## design

```yaml
inputs: []
outputs:
  - name: "return"
    type: "List[RCGConnector]"
```

```python
def _build_default_archetypes() -> List[RCGConnector]:
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
