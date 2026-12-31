---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.from_audit_dict.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.from_audit_dict

1. Reconstructs a valid 13-key dict back into an equal `RCGReferenceEnvelope` with `isinstance(env.ref_ids, tuple)`.
2. Raises `ReferenceOnlyViolationError(violation_code='FORBIDDEN_PAYLOAD_KEY')` if `payload`, `code`, `traceback`, or `plain_summary` is present.
3. Raises `ReferenceOnlyViolationError(violation_code='UNKNOWN_ENVELOPE_KEY')` on extra unknown keys or missing required keys, and rejects bare string `ref_ids`.
