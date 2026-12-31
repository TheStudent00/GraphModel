---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.attach_learned_operator.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.attach_learned_operator

1. Attaching `_rank4_bilinear` with `weight_ref='w_rel_rank4_v1'` and `rank=4` sets `hook.rank == 4`, `hook.weight_ref == 'w_rel_rank4_v1'`, and `hook.mode == 'learned_operator'`.
2. All existing `ConnectorBinding` instances sharing `@rcg/connector/defines_to_uses_var` immediately invoke the newly attached `_custom_fn` via `reg.get_connector(b.connector_id).operator_slot.forward_latent(...)`.
