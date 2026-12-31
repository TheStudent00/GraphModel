---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope

1. Normalizes aliases (`'m2'` -> `'operations_coordinating'`, `'m3b'` -> `'code_builder'`) and derives `@rcg/liaison/implementation_liaison` automatically when `liaison='implementation_liaison'`.
2. Raises `ReferenceOnlyViolationError(violation_code='UNREGISTERED_RCG_REF')` when `bridge` is provided and `target_ref` has not yet been written to the Active `Reflective Call Graph` Hub.
3. Raises `ReferenceOnlyViolationError(violation_code='ETA_FIREWALL_VIOLATION')` when `receiver_module='m3'` and `control_ref='@rcg/ops/eta_build'` (and scrubs to `None` only when `scrub_eta_control_for_m3=True`).
4. Raises `ReferenceOnlyViolationError(violation_code='INVALID_LIAISON')` if `liaison` is supplied by a non-`M2` sender.
