---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.ReferenceOnlyViolationError
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: ReferenceOnlyViolationError
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_0_ReferenceOnlyViolationError/CORE_0_5_1_0_0_ReferenceOnlyViolationError.md
super_node:
    name: reference_envelope
    path: ../CORE_0_5_1_0_reference_envelope.md
sub_nodes:
    - name: to_audit_dict
      path: node_0_5_1_0_0_0_to_audit_dict/CORE_0_5_1_0_0_0_to_audit_dict.md
---

# CORE 0_5_1_0_0 — ReferenceOnlyViolationError

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.ReferenceOnlyViolationError
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reference_envelope](../CORE_0_5_1_0_reference_envelope.md)

## sub_nodes

- [to_audit_dict](node_0_5_1_0_0_0_to_audit_dict/CORE_0_5_1_0_0_0_to_audit_dict.md) — Serializes a `ReferenceOnlyViolationError` into a bounded, JSON-safe, leak-sanitized diagnostic dictionary for `stage_messages.json` and unit tests.

## definition

Deterministic exception (`ValueError` subclass) raised whenever envelope construction, validation, routing, dereferencing, or transcript auditing detects a non-reference payload leak, malformed `@rcg/...` URI, unregistered Hub node, or `M3` ETA firewall breach.

## closed_violation_codes

Every raised instance MUST set `violation_code` to one of the exact closed constant strings in `VIOLATION_CODES`:

1. `NON_ENVELOPE_OBJECT`: Candidate is not an `RCGReferenceEnvelope` (or non-mapping during deserialization).
2. `FORBIDDEN_PAYLOAD_KEY`: Raw dict or legacy `Message` carries a forbidden raw-content field (`payload`, `code`, `source`, `prompt`, `prose`, `spec_text`, `traceback`, `error_trace`, `test_code`, `io_cases`, `plain_summary`, `evidence`, `raw_text`, `context`, `messages`).
3. `UNKNOWN_ENVELOPE_KEY`: Input mapping contains keys outside `RCGReferenceEnvelope`'s exact 13 allowed fields.
4. `INVALID_RCG_URI`: Checked NEXT after `RAW_PAYLOAD_IN_URI` (except non-strings are rejected immediately as `INVALID_RCG_URI`): triggers on non-strings, plain internal ASCII spaces (`" "`) without raw payload markers, length `> 256`, missing `@rcg/` prefix, bare `@rcg`/`@rcg/`, empty segments (`//`), relative traversal (`.`/`..`), or characters failing `^@rcg(?:/[A-Za-z0-9_.-]+)+$`.
5. `RAW_PAYLOAD_IN_URI`: Checked FIRST on string candidates: triggers on control whitespace (`\n`, `\r`, `\t`) OR embedded code/traceback/fenced-block markers (`Traceback`, `def `, `class `, `import `, `return `, `assert `, `AssertionError`, triple backticks).
6. `INVALID_MODULE_ID`: `sender_module` or `receiver_module` is not a canonical module identifier.
7. `INVALID_RELATION`: `relation` is outside `ALLOWED_ENVELOPE_RELATIONS`.
8. `INVALID_INTENT`: `intent` is outside `ALLOWED_ENVELOPE_INTENTS` or fails `^[a-z][a-z0-9_]{1,47}$`.
9. `INVALID_LIAISON`: `liaison` is non-`None` and not in `ALLOWED_M2_LIAISONS`, or set when `sender_module != "operations_coordinating"`.
10. `ETA_FIREWALL_VIOLATION`: Envelope targeting `code_builder` (`M3`) references an ETA/budget node (`@rcg/ops/eta*`, `@rcg/ops/budget*`, or `_ETA_KEY_RE` match) in `control_ref` or `ref_ids`.
11. `UNREGISTERED_RCG_REF`: Write-Before-Send check failed because one or more `@rcg/...` URIs do not exist in `TwoRCGBridge` (`[0_5_0_0]`).
12. `OUTER_DOOR_MISUSE`: Attempted raw-payload crossing outside the strictly audited `m1_entry` or `m5_exit` outer doors.
13. `TRANSCRIPT_LEAK`: `audit_envelope_transcript` detected raw payload or held-out test tokens in `stage_messages.json` or `stage_messages_transcript.md`.

## constructor_contract

- `__init__(self, message: str, *, violation_code: str, offending_field: str = "", offending_value_preview: str = "", envelope_id: str = "", sender_module: str = "", receiver_module: str = "") -> None`
- Calls `super().__init__(f"[{violation_code}] {message}")` and stores all structured attributes as read-only strings.
- Validates `violation_code in VIOLATION_CODES`; defaults unknown internal tags to raising `ValueError` during test development so codes stay strictly closed.

## design

```yaml
bases:
  - ValueError
inputs:
  - name: message
    type: str
    description: "Plain-English human-readable description of the reference-only contract violation."
  - name: violation_code
    type: str
    kw_only: true
    description: "Closed violation identifier from VIOLATION_CODES."
  - name: offending_field
    type: str
    default: '""'
    kw_only: true
    description: "Exact envelope attribute or JSON key that triggered the violation."
  - name: offending_value_preview
    type: str
    default: '""'
    kw_only: true
    description: "Short pre-sanitized preview (truncated to <= 80 chars in to_audit_dict)."
  - name: envelope_id
    type: str
    default: '""'
    kw_only: true
    description: "Envelope ID if available at detection time."
  - name: sender_module
    type: str
    default: '""'
    kw_only: true
    description: "Normalized sender module ID if available."
  - name: receiver_module
    type: str
    default: '""'
    kw_only: true
    description: "Normalized receiver module ID if available."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Primary raiser of ReferenceOnlyViolationError across all internal module boundaries."
sub_nodes:
  - to_audit_dict
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (re-exported by `mind_logistics.py`).
