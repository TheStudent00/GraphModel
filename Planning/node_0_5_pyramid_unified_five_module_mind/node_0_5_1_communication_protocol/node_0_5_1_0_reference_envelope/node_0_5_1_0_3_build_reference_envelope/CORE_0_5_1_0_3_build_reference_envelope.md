---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: build_reference_envelope
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_3_build_reference_envelope/CORE_0_5_1_0_3_build_reference_envelope.md
super_node:
    name: reference_envelope
    path: ../CORE_0_5_1_0_reference_envelope.md
sub_nodes: []
---

# CORE 0_5_1_0_3 — build_reference_envelope

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reference_envelope](../CORE_0_5_1_0_reference_envelope.md)

## sub_nodes

*(none yet)*

## definition

Canonical Write-Before-Send factory that normalizes module endpoints, validates closed relation/intent/liaison tokens, enforces the `M3` ETA reference firewall, optionally verifies Hub registration in `TwoRCGBridge`, and returns a validated frozen `RCGReferenceEnvelope`.

## algorithm_steps

1. Normalize `sender_module` and `receiver_module` via `normalize_module_id`; wrap `ValueError` into `ReferenceOnlyViolationError(violation_code="INVALID_MODULE_ID")`.
2. Validate `liaison`: if non-`None`, verify `sender_module == "operations_coordinating"` and `liaison in ALLOWED_M2_LIAISONS` (`{"implementation_liaison", "laboratory_liaison", "delivery_liaison"}`); otherwise raise `ReferenceOnlyViolationError(violation_code="INVALID_LIAISON")`.
3. Derive default `sender_ref` (`f"@rcg/liaison/{liaison}"` if `liaison` else `f"@rcg/module/{sender_module}"`) and `receiver_ref` (`f"@rcg/module/{receiver_module}"`) when omitted, then canonicalize `sender_ref`, `receiver_ref`, `target_ref`, optional `control_ref`, and every element of `ref_ids` through `normalize_rcg_uri`.
4. Deduplicate `ref_ids` while preserving order (`tuple(dict.fromkeys(norm_refs))`), ensuring `target_ref` is not duplicated redundantly if callers also listed it (optional retention allowed in `all_refs()`, deduplicated deterministically).
5. Enforce closed `relation in ALLOWED_ENVELOPE_RELATIONS` and `intent in ALLOWED_ENVELOPE_INTENTS`; raise `INVALID_RELATION` or `INVALID_INTENT` on mismatch.
6. Enforce the **`M3` ETA Reference Firewall**: if `receiver_module == "code_builder"`, verify neither `control_ref` nor any URI in `ref_ids` / `target_ref` matches `_ETA_REF_SEGMENT_RE` (`eta`, `budget`, `buffer`, `turns_remaining`, `chronology_gate`). If `scrub_eta_control_for_m3=True` and ONLY `control_ref` violates, set `control_ref = None`; otherwise raise `ReferenceOnlyViolationError(violation_code="ETA_FIREWALL_VIOLATION")`.
7. Generate `envelope_id = envelope_id or f"env_{int(tick):04d}_{sender_module}_to_{receiver_module}"` and `timestamp = float(timestamp if timestamp is not None else time.time())`.
8. Instantiate `RCGReferenceEnvelope(...)`, perform a lazy function-local import `from .dereference_and_validation import assert_reference_only_envelope` inside the function body (`reference_envelope.py` has zero top-level runtime imports from `dereference_and_validation.py`, preventing circular import cycles while `dereference_and_validation.py` imports from `reference_envelope.py` at module top level), and invoke `assert_reference_only_envelope(env, bridge=bridge, verify_registered=verify_registered)` so Write-Before-Send is enforced BEFORE the envelope ever leaves the sender.

## rcg_read_write_contract

- **Reads (Optional Hub Existence Check):** When `bridge` is provided and `verify_registered=True`, checks that `target_ref`, every `ref_id`, and non-`None` `control_ref` resolve in `TwoRCGBridge` (`[0_5_0_0]`) — proving the sender executed Write-Before-Send before emitting the envelope.
- **Writes:** None (pure constructor; callers MUST write nodes/connectors into `[0_5_0]` prior to calling `build_reference_envelope`).

## edge_cases_and_invariants

- Rejects `ref_ids` passed as a bare `str` (must be a `Sequence[str]` that is not `str`/`bytes`) so a single URI string is never split into single characters.
- Guarantees zero raw payload arguments exist in its function signature (`payload`, `plain_summary`, `code`, `evidence` are deliberately absent from `build_reference_envelope`).

## design

```yaml
inputs:
  - name: sender_module
    type: str
    description: "Sender module name or alias normalized via normalize_module_id."
  - name: receiver_module
    type: str
    description: "Receiver module name or alias normalized via normalize_module_id."
  - name: target_ref
    type: str
    description: "Primary @rcg/... Hub URI acted upon by receiver."
  - name: ref_ids
    type: Sequence[str]
    default: "()"
    description: "Supporting @rcg/... Hub URIs (never a bare str)."
  - name: relation
    type: str
    kw_only: true
    description: "Typed handoff relation from ALLOWED_ENVELOPE_RELATIONS."
  - name: intent
    type: str
    kw_only: true
    description: "Short identifier intent token from ALLOWED_ENVELOPE_INTENTS."
  - name: control_ref
    type: Optional[str]
    default: "None"
    kw_only: true
    description: "Optional @rcg/ops/... scheduling/control URI."
  - name: liaison
    type: Optional[str]
    default: "None"
    kw_only: true
    description: "Optional M2 liaison identifier (only valid when sender is operations_coordinating)."
  - name: sender_ref
    type: Optional[str]
    default: "None"
    kw_only: true
    description: "Optional explicit @rcg/module/* or @rcg/liaison/* sender URI."
  - name: receiver_ref
    type: Optional[str]
    default: "None"
    kw_only: true
    description: "Optional explicit @rcg/module/* receiver URI."
  - name: tick
    type: int
    default: "0"
    kw_only: true
    description: "Monotonic logistics bus tick."
  - name: timestamp
    type: Optional[float]
    default: "None"
    kw_only: true
    description: "Optional explicit UTC epoch timestamp."
  - name: envelope_id
    type: Optional[str]
    default: "None"
    kw_only: true
    description: "Optional explicit envelope ID."
  - name: bridge
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional TwoRCGBridge ([0_5_0_0]) used to verify Write-Before-Send registration."
  - name: verify_registered
    type: bool
    default: "True"
    kw_only: true
    description: "When True and bridge is supplied, asserts every URI is registered in the Hub."
  - name: scrub_eta_control_for_m3
    type: bool
    default: "False"
    kw_only: true
    description: "When True, scrubs an ETA control_ref to None for code_builder instead of raising."
outputs:
  name: envelope
  type: RCGReferenceEnvelope
  description: "Pre-validated immutable RCGReferenceEnvelope ready for MindLogisticsBus routing."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised on invalid module/liaison/relation/intent, malformed URI, M3 ETA firewall breach, or unregistered Hub reference."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Called as final gate before returning the constructed envelope."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: "Queried when bridge is supplied to confirm Write-Before-Send."
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (`build_reference_envelope`).
