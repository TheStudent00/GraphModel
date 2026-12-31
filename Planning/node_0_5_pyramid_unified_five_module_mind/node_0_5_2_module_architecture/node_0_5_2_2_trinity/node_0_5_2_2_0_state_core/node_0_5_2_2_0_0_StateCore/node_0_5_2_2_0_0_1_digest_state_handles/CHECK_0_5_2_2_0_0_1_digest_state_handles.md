---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core.StateCore.digest_state_handles.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core.StateCore.digest_state_handles

1. With `allow_llm=False`, returns `None` and makes `0` backend calls.
2. With `allow_llm=True`, `res.local_depth_used == 0` and `budget_counters['gpu_calls_used']` increments by exact `sum(res.call_counts.values())`.
