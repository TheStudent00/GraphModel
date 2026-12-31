---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison.ImplementationLiaison.dispatch_m3_reference_envelope.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison.ImplementationLiaison.dispatch_m3_reference_envelope

1. Dispatches valid `RCGReferenceEnvelope` packets to `m3a`, `m3b` (both `implement_node` and `repair_node`), and `m3c` (`author_tests`) with `local_depth_used == 0`.
2. Passing `control_ref='@rcg/ops/budget'` or an `@rcg/ops/eta_build` ref raises `ReferenceOnlyViolationError(violation_code='ETA_FIREWALL_VIOLATION')`.
3. Passing an unregistered `target_ref` raises `ReferenceOnlyViolationError(violation_code='UNREGISTERED_RCG_REF')` before bus dispatch.
