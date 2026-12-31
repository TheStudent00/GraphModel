---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.delivery_liaison.DeliveryLiaison.dispatch_m5_reference_envelope.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.delivery_liaison.DeliveryLiaison.dispatch_m5_reference_envelope

1. Selects `delivery_mode='verified_full'` (`relation='delivers_settled'`) when `open_refs` and `conflict_refs` are empty, and `delivery_mode='solved_vs_open_escalation'` (`relation='dispatches'`) otherwise.
2. Allows `control_ref='@rcg/ops/budget'` or `'@rcg/ops/escalation'` for `final_delivery` while passing `assert_reference_only_envelope`.
3. Contains zero banned condensation phrasing across projection directives, metadata, and `CHECK` assertions.
