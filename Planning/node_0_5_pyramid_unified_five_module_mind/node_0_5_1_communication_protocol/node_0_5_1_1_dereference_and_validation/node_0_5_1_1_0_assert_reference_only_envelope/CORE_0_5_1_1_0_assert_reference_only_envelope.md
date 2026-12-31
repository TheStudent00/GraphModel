---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: assert_reference_only_envelope
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_0_assert_reference_only_envelope/CORE_0_5_1_1_0_assert_reference_only_envelope.md
super_node:
    name: dereference_and_validation
    path: ../CORE_0_5_1_1_dereference_and_validation.md
sub_nodes: []
---

# CORE 0_5_1_1_0 — assert_reference_only_envelope

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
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

Zero-LLM deterministic runtime and test guard validating that an inter-module handoff is a strict `RCGReferenceEnvelope` containing only canonical, Hub-registered `@rcg/...` URIs with zero raw payload leaks and zero `M3` ETA firewall breaches.

## algorithm_steps

1. **Outer-Door Misuse Guard:** If `outer_door_context is not None`:
   - If `outer_door_context not in ("m1_entry", "m5_exit")`, raise `ReferenceOnlyViolationError(violation_code="OUTER_DOOR_MISUSE")`.
   - Even when `outer_door_context` is `"m1_entry"` or `"m5_exit"`, `assert_reference_only_envelope` NEVER waives strict validation on an internal envelope — outer doors apply exclusively to external input entering `M1` before envelope creation and compiled files leaving `M5` after settlement.
2. **Type & Raw-Dict Rejection:**
   - If `isinstance(envelope, dict)`: immediately scan keys against `FORBIDDEN_PAYLOAD_KEYS` (`payload`, `code`, `source`, `prompt`, `prose`, `spec_text`, `traceback`, `error_trace`, `test_code`, `io_cases`, `plain_summary`, `evidence`, `raw_text`, `context`, `messages`) -> raise `ReferenceOnlyViolationError(violation_code="FORBIDDEN_PAYLOAD_KEY")`; otherwise raise `ReferenceOnlyViolationError(violation_code="NON_ENVELOPE_OBJECT")` (callers must reconstruct via `RCGReferenceEnvelope.from_audit_dict` first).
   - If `not isinstance(envelope, RCGReferenceEnvelope)`: raise `ReferenceOnlyViolationError(violation_code="NON_ENVELOPE_OBJECT")`.
3. **Closed Routing Tokens & Module Endpoints:**
   - Verify `envelope.sender_module` and `envelope.receiver_module` are canonical values in `CANONICAL_MODULES` (`INVALID_MODULE_ID`).
   - Verify `envelope.relation in ALLOWED_ENVELOPE_RELATIONS` (`INVALID_RELATION`).
   - Verify `envelope.intent in ALLOWED_ENVELOPE_INTENTS` and matches `^[a-z][a-z0-9_]{1,47}$` (`INVALID_INTENT`).
   - If `envelope.liaison is not None`: require `envelope.sender_module == "operations_coordinating"` and `envelope.liaison in ALLOWED_M2_LIAISONS` (`INVALID_LIAISON`).
4. **Strict URI Grammar Check:**
   - Run `normalize_rcg_uri` on `sender_ref`, `receiver_ref`, `target_ref`, every element of `ref_ids` (requiring `isinstance(envelope.ref_ids, tuple)`), and `control_ref` if non-`None`.
   - `normalize_rcg_uri` enforces the exact violation order: `RAW_PAYLOAD_IN_URI` is checked FIRST on string URIs (triggering on control whitespace `\n`, `\r`, `\t` OR embedded code/traceback/fenced-block markers `Traceback`, `def `, `class `, `import `, `return `, `raise `, `assert `, `AssertionError`, triple backticks); `INVALID_RCG_URI` is checked NEXT (triggering on non-strings, plain internal ASCII spaces `" "` without raw payload markers, length `> 256`, missing `@rcg/` prefix, bare `@rcg`/`@rcg/`, empty segments `//`, relative traversal `.`/`..`, or characters failing `^@rcg(?:/[A-Za-z0-9_.-]+)+$`).
   - Enforce `sender_ref` starts with `@rcg/module/` or `@rcg/liaison/`, `receiver_ref` starts with `@rcg/module/` or `@rcg/liaison/`, and non-`None` `control_ref` starts with `@rcg/ops/`.
5. **`M3` ETA Reference Firewall:**
   - If `envelope.receiver_module == "code_builder"`, scan `target_ref`, every `ref_id`, and `control_ref` against `_ETA_REF_SEGMENT_RE` (`(?:^|[/_-])(?:eta|eta_build|eta_debug|eta_ticks|buffer|buffer_ticks|budget|budget_buffer|turn_budget|hidden_budget|turns_remaining|chronology_gate)(?:$|[/_-])`, case-insensitive). Any match raises `ReferenceOnlyViolationError(violation_code="ETA_FIREWALL_VIOLATION")`.
6. **Optional Write-Before-Send Hub Registration Check:**
   - If `bridge is not None` and `verify_registered` is `True`: check every URI in `envelope.all_refs(include_control=True, include_endpoints=False)` via `bridge.has_rcg_ref(uri)` (or `uri in bridge.dereference_rcg_refs(...)`); if any URI is missing, raise `ReferenceOnlyViolationError(violation_code="UNREGISTERED_RCG_REF", offending_value_preview=missing_uri)`.
7. Return `envelope` unchanged on pass.

## edge_cases_and_invariants

- Zero LLM calls, zero disk writes, `O(|ref_ids|)` runtime (`< 0.1 ms` per envelope).
- Legacy `mind_logistics.Message` objects carrying `payload: Dict[str, Any]` or `plain_summary: str` MUST be rejected with `NON_ENVELOPE_OBJECT` whenever passed through `assert_reference_only_envelope`.

## design

```yaml
inputs:
  - name: envelope
    type: Any
    description: "Candidate handoff object expected to be a valid RCGReferenceEnvelope."
  - name: bridge
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional TwoRCGBridge ([0_5_0_0]) used to verify Write-Before-Send registration."
  - name: verify_registered
    type: bool
    default: "True"
    kw_only: true
    description: "When True and bridge is supplied, fails loudly if any URI is not registered in the Hub."
  - name: outer_door_context
    type: Optional[str]
    default: "None"
    kw_only: true
    description: "Optional audit label; values outside ('m1_entry', 'm5_exit') fail with OUTER_DOOR_MISUSE."
outputs:
  name: validated_envelope
  type: RCGReferenceEnvelope
  description: "The exact validated RCGReferenceEnvelope instance on pass."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised deterministically on any non-envelope object, raw payload leak, invalid URI, invalid routing token, M3 ETA breach, unregistered Hub ref, or outer-door misuse."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope
    name: RCGReferenceEnvelope
    contract: "Enforces the 13-field reference-only schema."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.route_logistics_envelope
    name: route_logistics_envelope
    contract: "Invokes assert_reference_only_envelope before enqueueing any inter-module hop."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`assert_reference_only_envelope`).
