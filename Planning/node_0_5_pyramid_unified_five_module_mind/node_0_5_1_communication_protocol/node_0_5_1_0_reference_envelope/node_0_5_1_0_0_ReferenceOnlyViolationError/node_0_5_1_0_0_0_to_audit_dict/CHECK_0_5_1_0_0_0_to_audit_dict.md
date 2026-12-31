---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.ReferenceOnlyViolationError.to_audit_dict.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.ReferenceOnlyViolationError.to_audit_dict

1. Returns exact keys `envelope_id`, `message`, `offending_field`, `offending_value_preview`, `receiver_module`, `sender_module`, and `violation_code`.
2. Truncates a 500-character raw Python code snippet preview to `<= 80` characters and strips newlines so no raw code block echoes into `stage_messages.json`.
3. Bounds an oversized `> 1000`-character `message` (trimming `message` first while preserving `[VIOLATION_CODE]` prefix + `...` suffix, then trimming non-code fields if needed) so `len(json.dumps(err.to_audit_dict(), sort_keys=True).encode("utf-8")) <= 512` and `violation_code` remains intact.
4. Strips ETA/budget phrases from `message` and `offending_value_preview` and succeeds under `json.dumps(...)` when optional fields are `None`.
