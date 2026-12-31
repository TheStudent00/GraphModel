---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnector.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnector

1. Instantiating `RCGConnector` with an invalid `circuit_edge_type='unknown'` raises `ValueError` listing `VALID_EDGE_TYPES`.
2. Instantiating with `connector_id='custom_slug'` and `archetype_slug='custom_slug'` normalizes `connector_id` to `'@rcg/connector/custom_slug'`.
3. `RCGConnector.from_dict(conn.to_dict())` preserves `connector_id`, `base_certainty_profile`, and `operator_slot` metadata identically.
