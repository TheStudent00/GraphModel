---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.detach_learned_operator.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.detach_learned_operator

1. Calling `hook.detach_learned_operator()` after `attach_learned_operator` sets `hook._custom_fn is None`, restores `hook.mode == 'scalar_gain'`, and keeps `hook.weight_ref` intact.
2. Subsequent `hook.forward_latent([2.0, 4.0], binding_weight=0.5, attention_gain=1.5)` falls back cleanly to `[1.5, 3.0]`.
