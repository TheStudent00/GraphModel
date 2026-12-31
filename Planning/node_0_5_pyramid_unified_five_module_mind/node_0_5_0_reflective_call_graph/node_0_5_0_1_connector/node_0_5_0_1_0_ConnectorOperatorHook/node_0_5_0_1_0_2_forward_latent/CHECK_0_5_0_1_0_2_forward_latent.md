---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.forward_latent.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.forward_latent

1. Zero-param `scalar_gain` (`default_gain=1.0`) on `src_vec=[2.0, 4.0]`, `binding_weight=0.5`, `attention_gain=1.5` returns `[1.5, 3.0]`.
2. With `mode='residual_blend'`, `eff_gain=2.0` clamps `blend=1.0`, returning `src_vec` exactly without overshoot.
3. With an attached rank-4 bilinear `_custom_fn`, `forward_latent([2.0, 4.0], [4.0, 0.0], binding_weight=0.5, attention_gain=1.0)` returns `[1.0, 1.0]` and scales linearly to `[2.0, 2.0]` when `binding_weight=1.0`.
