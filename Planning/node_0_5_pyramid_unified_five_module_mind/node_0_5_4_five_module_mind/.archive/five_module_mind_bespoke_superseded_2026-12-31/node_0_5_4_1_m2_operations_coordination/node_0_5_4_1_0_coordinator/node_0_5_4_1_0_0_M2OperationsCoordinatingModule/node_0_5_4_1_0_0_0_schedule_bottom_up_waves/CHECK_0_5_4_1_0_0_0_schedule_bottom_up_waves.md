---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.schedule_bottom_up_waves.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.schedule_bottom_up_waves

1. Leaf `sub_node`s and exception classes always appear in earlier waves than `super_node` callers linked via `depends_on` or `sub_node_of`.
2. When `M4` emits a `blames_sub_node` edge to an unshielded leaf, that leaf moves into `blame_priority_refs` ahead of its caller; when the leaf is `Rung 0` shielded without traced error frames, blame stays on the caller.
3. Directed cycles in `depends_on` raise `ValueError` deterministically without mutating `ActiveRCGCircuit`.
