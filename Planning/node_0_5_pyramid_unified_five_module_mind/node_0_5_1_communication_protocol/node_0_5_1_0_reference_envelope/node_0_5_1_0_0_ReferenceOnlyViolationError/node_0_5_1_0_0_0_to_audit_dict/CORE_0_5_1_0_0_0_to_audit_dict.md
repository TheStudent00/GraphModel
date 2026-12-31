---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.ReferenceOnlyViolationError.to_audit_dict
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: to_audit_dict
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_0_ReferenceOnlyViolationError/node_0_5_1_0_0_0_to_audit_dict/CORE_0_5_1_0_0_0_to_audit_dict.md
super_node:
    name: ReferenceOnlyViolationError
    path: ../CORE_0_5_1_0_0_ReferenceOnlyViolationError.md
sub_nodes: []
---

# CORE 0_5_1_0_0_0 — to_audit_dict

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.ReferenceOnlyViolationError.to_audit_dict
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ReferenceOnlyViolationError](../CORE_0_5_1_0_0_ReferenceOnlyViolationError.md)

## sub_nodes

*(none yet)*

## definition

Serializes a `ReferenceOnlyViolationError` into a bounded, JSON-safe, leak-sanitized diagnostic dictionary for `stage_messages.json` and unit tests.

## algorithm_steps

1. Read `self.violation_code`, `self.offending_field`, `self.offending_value_preview`, `self.envelope_id`, `self.sender_module`, `self.receiver_module`, and `str(self)` (`message`).
2. Sanitize `offending_value_preview` by collapsing newlines/tabs to single spaces, stripping any ETA/budget tokens via `strip_eta_from_text`, and truncating strictly to `<= 80` characters with an ellipsis suffix `...` plus `len(raw)` character count tag so raw leaked source code, prose, or tracebacks are never echoed verbatim into audit logs.
3. Return a plain JSON-serializable `dict` with deterministic sorted keys: `{"envelope_id", "message", "offending_field", "offending_value_preview", "receiver_module", "sender_module", "violation_code"}`.

## edge_cases_and_invariants

- Never raises during serialization even if optional metadata fields (`envelope_id`, `sender_module`, `receiver_module`) are `None` or empty strings; coerces missing strings to `""`.
- Guarantees `json.dumps(err.to_audit_dict())` always succeeds and never exceeds `512` bytes.

## design

```yaml
inputs:
  - name: self
    type: ReferenceOnlyViolationError
    description: "Raised violation instance whose structured fields are being serialized."
outputs:
  name: audit_record
  type: Dict[str, str]
  description: "Bounded, JSON-safe diagnostic mapping containing violation_code, offending_field, sanitized preview (<= 80 chars), envelope_id, sender_module, receiver_module, and message."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.audit_envelope_transcript
    name: audit_envelope_transcript
    contract: "Consumes to_audit_dict() entries inside TranscriptAuditReport.violations."
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (`ReferenceOnlyViolationError.to_audit_dict`).
