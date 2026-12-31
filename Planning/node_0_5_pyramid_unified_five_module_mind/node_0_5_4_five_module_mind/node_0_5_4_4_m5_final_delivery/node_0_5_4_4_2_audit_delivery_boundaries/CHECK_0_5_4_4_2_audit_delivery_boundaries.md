---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.audit_delivery_boundaries.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.audit_delivery_boundaries

1. Verify `audit_delivery_boundaries` flags any `ReferenceOnlyViolationError` in `stage_messages.json`, any `ETA` key/phrase leak to `M3`, any `M2` code/repair intrusion, and any non-zero `m4_llm_calls` or `m5_llm_calls`.
2. Verify clean reference-only runs with `0` `ETA` leaks, `0` `M2` intrusions, and `0` `M4`/`M5` LLM calls return `all_boundaries_held=True`.
