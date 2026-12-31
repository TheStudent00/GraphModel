---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core.ContextCore.should_activate.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core.ContextCore.should_activate

1. Returns `False` for `context_text='Context: active.'` with empty priors, empty `context_refs`, and empty circuit neighborhood.
2. Returns `True` as soon as `prior_rcg_summary`, `prior_latent_ids`, `context_refs`, or `circuit.received_context[target_ref]` is populated.
