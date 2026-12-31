---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.core.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.core

1. Every `LosslessCore` rejects raw-payload non-envelope inputs via `assert_reference_only_envelope` (except outer-door `M1` entry).
2. `attach_front_door_and_gains` resolves `@rcg/...` refs in `O(1)` and produces finite `4D` `attention_gain_v1` weights for all slots.
3. `commit_and_emit_refs` writes nodes and connector edges into `[0_5_0]` prior to emitting strictly `@rcg/...` references.
