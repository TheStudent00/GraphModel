---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.audit_envelope_transcript
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: audit_envelope_transcript
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_4_audit_envelope_transcript/CORE_0_5_1_1_4_audit_envelope_transcript.md
super_node:
    name: dereference_and_validation
    path: ../CORE_0_5_1_1_dereference_and_validation.md
sub_nodes: []
---

# CORE 0_5_1_1_4 — audit_envelope_transcript

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.audit_envelope_transcript
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [dereference_and_validation](../CORE_0_5_1_1_dereference_and_validation.md)

## sub_nodes

*(none yet)*

## definition

Deterministic zero-LLM auditor scanning `stage_messages.json` and `stage_messages_transcript.md` to certify `100%` `RCGReferenceEnvelope` conformance, zero raw-payload leaks, zero `M3` ETA leaks, zero held-out grading leaks, and strict two-outer-door boundary compliance.

## stage_messages_audit_schema

Expected canonical `stage_messages.json` top-level structure:

- `"protocol_version"`: `"rcg_reference_only_v1"`
- `"total_envelopes"`: `int` (equals `len(envelopes)`)
- `"envelopes"`: `List[Dict[str, Any]]` — each entry is either an exact 13-key `RCGReferenceEnvelope.to_audit_dict()` or `{"envelope": <13-key dict>, "routed_via": <str>}`
- `"outer_door_events"`: `List[Dict[str, str]]` — optional audited boundary markers restricted strictly to `{"door": "m1_entry" | "m5_exit", "target_ref": "@rcg/...", "tick": int}`

## algorithm_steps

1. Load and parse `json_path` (`stage_messages.json`); if missing or invalid JSON, record a `TRANSCRIPT_LEAK` violation.
2. Verify `"protocol_version" == "rcg_reference_only_v1"` and verify no legacy `"messages"` array carrying raw `"payload"` dicts exists; if found, record `FORBIDDEN_PAYLOAD_KEY` violations.
3. For every entry in `"envelopes"`:
   - Unwrap `env_dict = entry["envelope"] if "envelope" in entry else entry`.
   - Reconstruct via `RCGReferenceEnvelope.from_audit_dict(env_dict)` and validate via `assert_reference_only_envelope(env, bridge=bridge, verify_registered=(bridge is not None))`.
   - Catch any `ReferenceOnlyViolationError`, append `err.to_audit_dict()` to `violations`, and increment `eta_leak_count` if `err.violation_code == "ETA_FIREWALL_VIOLATION"`.
   - Verify monotonic `tick` ordering across recorded hops.
4. For every entry in `"outer_door_events"`:
   - Verify `door in ("m1_entry", "m5_exit")` (`OUTER_DOOR_MISUSE` otherwise) and verify `target_ref` passes `normalize_rcg_uri` without carrying raw payload text.
5. Scan raw text of `json_path` and optional `md_path` (`stage_messages_transcript.md`):
   - Check for forbidden raw-code / traceback markers (`Traceback (most recent call last):`, fenced python blocks ```` ```python ````, `def `, `AssertionError:`) -> record `TRANSCRIPT_LEAK` violations.
   - For each pattern in `held_out_patterns`: case-insensitive substring/regex scan -> increment `held_out_leak_count` and record `TRANSCRIPT_LEAK` violation (never echoing the secret held-out test string verbatim in the violation message).
6. Assemble deterministic `TranscriptAuditReport` dict:
   - `{"passed": len(violations) == 0, "total_envelopes": int, "violation_count": len(violations), "violations": List[Dict[str, str]], "eta_leak_count": int, "held_out_leak_count": int, "outer_door_events": int}`.
7. If `strict=True` and `not report["passed"]`, raise `ReferenceOnlyViolationError(violation_code="TRANSCRIPT_LEAK", offending_field="stage_messages.json", offending_value_preview=f"{len(violations)} violations")`.
8. Return `report`.

## edge_cases_and_invariants

- Runs cleanly offline without a live GPU or `TwoRCGBridge` (when `bridge=None`, checks full schema, URI grammar, ETA firewall, outer-door bounds, raw-payload markers, and held-out leakage; when `bridge` is supplied, additionally checks Write-Before-Send Hub existence).
- Invoked automatically by `M5` (`[0_5_4_4]`) and `orchestrator.audit_stage_intermediate_artifacts` (`[0_5_4_5]`) at every stage gate.

## design

```yaml
inputs:
  - name: json_path
    type: Union[Path, str]
    description: "Path to stage_messages.json produced by MindLogisticsBus."
  - name: md_path
    type: Optional[Union[Path, str]]
    default: "None"
    kw_only: true
    description: "Optional path to stage_messages_transcript.md to scan for raw-code or held-out leaks."
  - name: bridge
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional TwoRCGBridge ([0_5_0_0]) for verifying every logged URI exists in the Hub."
  - name: held_out_patterns
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Held-out test identifiers or sentinel patterns forbidden from appearing anywhere in transcripts."
  - name: strict
    type: bool
    default: "False"
    kw_only: true
    description: "When True, raises ReferenceOnlyViolationError(violation_code='TRANSCRIPT_LEAK') if any violation is found."
outputs:
  name: audit_report
  type: Dict[str, Any]
  description: "TranscriptAuditReport containing passed, total_envelopes, violation_count, violations, eta_leak_count, held_out_leak_count, and outer_door_events."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised when strict=True and one or more transcript violations are detected."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery
    name: m5_final_delivery
    contract: "Runs audit_envelope_transcript before certifying settled delivery."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator
    name: orchestrator
    contract: "Invokes audit_envelope_transcript inside stage intermediate artifact audits."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`audit_envelope_transcript`).
