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
2. Sanitize `message` by collapsing control whitespace (`[\r\n\t]+`) to spaces and stripping ETA/budget phrases from the message body via `strip_eta_from_text` while preserving the `[VIOLATION_CODE]` prefix intact; sanitize `offending_value_preview` via `_sanitize_audit_preview(..., max_len=80)` (collapsing control whitespace, stripping ETA/budget phrases, and truncating to `<= 80` characters with `... [len={raw_len}]` suffix so raw source code, prose, or tracebacks never echo verbatim).
3. Assemble the 7-key sorted JSON-safe `dict`: `{"envelope_id", "message", "offending_field", "offending_value_preview", "receiver_module", "sender_module", "violation_code"}`.
4. Enforce the deterministic `<= 512`-byte UTF-8 JSON cap (`len(json.dumps(result, sort_keys=True).encode("utf-8")) <= 512`):
   - First, while `len(msg) > 8` and encoded size `> 512`, trim `message` in bounded steps (`msg[:-step].rstrip() + "..."`), preserving the `[VIOLATION_CODE]` prefix with a `...` suffix whenever possible.
   - Second, if encoded size is still `> 512`, trim non-code fields one character at a time in order `("offending_value_preview", "offending_field", "envelope_id", "sender_module", "receiver_module")`.
   - Third, if encoded size is still `> 512`, trim `message` further while ALWAYS preserving `violation_code` intact.
5. Return `result`.

## edge_cases_and_invariants

- Never raises during serialization even if optional metadata fields (`envelope_id`, `sender_module`, `receiver_module`) are `None` or empty strings; coerces missing strings to `""`.
- Guarantees `len(json.dumps(err.to_audit_dict(), sort_keys=True).encode("utf-8")) <= 512` even when `message` exceeds `1000` characters, while always preserving `violation_code`.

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
