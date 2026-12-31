---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core

1. `StateCore` initializes with `local_depth == 0`, `pyramid_basis == '2d'`, and `section_size >= 320`.
2. Every working-state delta commits to `@rcg/ops/<module_name>/state` before returning its `@rcg/...` reference.
3. Folder-backed `StateCore` class and nested method nodes have zero `has_core: false` entries.
