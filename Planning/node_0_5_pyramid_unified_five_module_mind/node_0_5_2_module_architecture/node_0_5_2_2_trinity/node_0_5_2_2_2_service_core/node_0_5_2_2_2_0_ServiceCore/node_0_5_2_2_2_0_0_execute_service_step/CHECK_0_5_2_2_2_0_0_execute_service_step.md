---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.ServiceCore.execute_service_step.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.ServiceCore.execute_service_step

1. Raises `RuntimeError` immediately when `allow_llm=False`.
2. Merges `prior_latent_ids`, `context_latent_ids`, and `state_latent_ids` in deduplicated priority order.
3. When `commit_node_id` and `bridge` are set, resulting `apex_handle` is retrievable via `bridge.dereference_rcg_refs([commit_node_id])`.
