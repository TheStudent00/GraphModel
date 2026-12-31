---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook

1. Default instantiation produces `mode='scalar_gain'`, `default_gain=1.0`, `rank=0`, `weight_ref=''`, `_custom_fn=None`.
2. `to_dict()` emits exactly `{'mode', 'default_gain', 'rank', 'weight_ref'}` with no `_custom_fn` key even when a callable is attached.
3. `ConnectorOperatorHook.from_dict(hook.to_dict())` round-trips all 4 serializable metadata fields faithfully.
