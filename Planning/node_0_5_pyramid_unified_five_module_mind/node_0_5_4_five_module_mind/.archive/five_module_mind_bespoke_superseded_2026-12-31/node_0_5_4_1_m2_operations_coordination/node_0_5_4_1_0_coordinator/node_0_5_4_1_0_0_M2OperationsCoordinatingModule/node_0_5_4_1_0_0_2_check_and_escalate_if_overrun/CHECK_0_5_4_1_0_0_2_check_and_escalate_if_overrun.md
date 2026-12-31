---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.check_and_escalate_if_overrun.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.check_and_escalate_if_overrun

1. Returns `None` when `turns_elapsed <= eta_build + eta_debug + buffer` without mutating `overrun_escalated` or waking `DeliveryLiaison`.
2. When `turns_elapsed > total_budget`, sets `overrun_escalated=True`, registers `@rcg/ops/escalation`, and dispatches an `RCGReferenceEnvelope` with partitioned `solved_node_refs` and `open_node_refs` passing `assert_reference_only_envelope`.
3. Any URI present in both `solved_node_refs` and `open_node_refs` (or carrying unresolved conflict edges) is routed deterministically to `open_node_refs`.
