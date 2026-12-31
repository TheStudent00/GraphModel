---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.export_messages.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.export_messages

1. Emits `"protocol_version": "rcg_reference_only_v1"`, matching `"total_envelopes"`, `"envelopes"`, and `"outer_door_events"` with zero legacy `"messages"` or raw payload keys.
2. When `json_path` is provided, writes valid sorted JSON that passes `audit_envelope_transcript(..., strict=True)`.
