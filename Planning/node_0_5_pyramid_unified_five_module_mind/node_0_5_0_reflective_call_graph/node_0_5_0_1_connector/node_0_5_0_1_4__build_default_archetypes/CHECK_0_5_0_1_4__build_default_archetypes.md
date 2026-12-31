---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector._build_default_archetypes.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector._build_default_archetypes

1. `_build_default_archetypes()` returns 10 unique `RCGConnector` instances whose `connector_id`s all begin with `'@rcg/connector/'`.
2. Every archetype passes `RCGConnector.__post_init__` validation against `VALID_EDGE_TYPES`.
3. `overrides_local_scope_of` has `operator_slot.default_gain == 0.25` and `scope_mode == 'LOCAL_CONTRACT_OVERRIDDEN'`; `verifies_contract` has `default_gain == 1.2` and `is_solver_proven == True`.
