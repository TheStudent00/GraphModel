---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorBinding.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorBinding

1. `ConnectorBinding` has `__slots__` and no `__dict__` attribute.
2. `to_compact_row` emits a 4-element list when `commit_epoch` and `instance_payload_ref` are empty, 5 elements when only `commit_epoch` is set, and 6 elements when `instance_payload_ref` is non-empty.
3. `key()` returns `(connector_id, src_node_id, dst_node_id)` and `pyramid_weight` is rounded to 6 decimal places.
