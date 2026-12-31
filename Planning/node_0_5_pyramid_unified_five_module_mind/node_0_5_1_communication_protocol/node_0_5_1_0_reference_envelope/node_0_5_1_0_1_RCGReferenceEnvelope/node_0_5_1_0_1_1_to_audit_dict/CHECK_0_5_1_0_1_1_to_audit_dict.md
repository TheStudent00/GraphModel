---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.to_audit_dict.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.to_audit_dict

1. Returns exact 13 keys matching `ENVELOPE_ALLOWED_KEYS` with `ref_ids` as `list[str]` and zero forbidden payload keys.
2. Round-trips identically through `json.loads(json.dumps(env.to_audit_dict()))` and `RCGReferenceEnvelope.from_audit_dict(...)`.
