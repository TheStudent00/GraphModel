---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core

1. `ContextCore.should_activate` returns `False` and incurs `0` GPU encode/mix calls when no prior notes, `received_context`, conflicts, or neighborhood refs exist.
2. `activate_rcg_context` weights `Rung 0` witnesses and in-scope glossary handles higher than stale or disputed priors via `attention_gain_v1`.
3. Folder-backed `ContextCore` and its two nested methods contain zero `has_core: false` entries.
