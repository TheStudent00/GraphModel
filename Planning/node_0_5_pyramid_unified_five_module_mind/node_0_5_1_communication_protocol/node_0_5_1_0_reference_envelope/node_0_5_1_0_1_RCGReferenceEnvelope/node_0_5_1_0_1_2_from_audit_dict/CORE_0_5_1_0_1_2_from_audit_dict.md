---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.from_audit_dict
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: from_audit_dict
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_1_RCGReferenceEnvelope/node_0_5_1_0_1_2_from_audit_dict/CORE_0_5_1_0_1_2_from_audit_dict.md
super_node:
    name: RCGReferenceEnvelope
    path: ../CORE_0_5_1_0_1_RCGReferenceEnvelope.md
sub_nodes: []
---

# CORE 0_5_1_0_1_2 — from_audit_dict

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.from_audit_dict
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [RCGReferenceEnvelope](../CORE_0_5_1_0_1_RCGReferenceEnvelope.md)

## sub_nodes

*(none yet)*

## definition

Classmethod reconstructing an `RCGReferenceEnvelope` from a `stage_messages.json` entry while strictly rejecting forbidden payload keys, unknown keys, or invalid URIs.

## algorithm_steps

1. Verify `isinstance(data, dict)`; otherwise raise `ReferenceOnlyViolationError(violation_code="NON_ENVELOPE_OBJECT")`.
2. Scan `data.keys()` against `FORBIDDEN_PAYLOAD_KEYS` first — if any match, raise `ReferenceOnlyViolationError(violation_code="FORBIDDEN_PAYLOAD_KEY", offending_field=key)`.
3. Check for any key outside `ENVELOPE_ALLOWED_KEYS`; if found, raise `ReferenceOnlyViolationError(violation_code="UNKNOWN_ENVELOPE_KEY", offending_field=key)`.
4. Check all required keys (`envelope_id`, `sender_module`, `sender_ref`, `receiver_module`, `receiver_ref`, `target_ref`, `ref_ids`, `relation`, `intent`) are present; otherwise raise `ReferenceOnlyViolationError(violation_code="UNKNOWN_ENVELOPE_KEY")`.
5. Coerce `ref_ids` (must be `list` or `tuple` of strings, never a bare `str` or `dict`) into `tuple(ref_ids)`, instantiate `cls(...)`, and run `assert_reference_only_envelope(env)` before returning.

## edge_cases_and_invariants

- Rejecting bare `str` for `ref_ids` prevents silent character-by-character iteration bugs.
- Guarantees that tampered or legacy dict-payload `stage_messages.json` entries fail loudly during `audit_envelope_transcript`.

## design

```yaml
decorator: classmethod
inputs:
  - name: cls
    type: Type[RCGReferenceEnvelope]
    description: "Target envelope class."
  - name: data
    type: Dict[str, Any]
    description: "Deserialized JSON dictionary from stage_messages.json."
outputs:
  name: envelope
  type: RCGReferenceEnvelope
  description: "Validated frozen RCGReferenceEnvelope reconstructed from data."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised on non-dict input, forbidden payload keys, unknown/missing keys, invalid ref_ids container, or post-construction validation failure."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.audit_envelope_transcript
    name: audit_envelope_transcript
    contract: "Invokes from_audit_dict on every recorded hop in stage_messages.json."
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (`RCGReferenceEnvelope.from_audit_dict`).
