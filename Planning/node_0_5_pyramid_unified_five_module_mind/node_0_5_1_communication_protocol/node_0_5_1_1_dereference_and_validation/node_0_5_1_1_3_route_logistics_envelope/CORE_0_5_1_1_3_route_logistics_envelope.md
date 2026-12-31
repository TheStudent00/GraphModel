---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.route_logistics_envelope
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: route_logistics_envelope
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_3_route_logistics_envelope/CORE_0_5_1_1_3_route_logistics_envelope.md
super_node:
    name: dereference_and_validation
    path: ../CORE_0_5_1_1_dereference_and_validation.md
sub_nodes: []
---

# CORE 0_5_1_1_3 — route_logistics_envelope

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.route_logistics_envelope
- **level:** 4
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [dereference_and_validation](../CORE_0_5_1_1_dereference_and_validation.md)

## sub_nodes

*(none yet)*

## definition

`MindLogisticsBus` method validating and routing strict `RCGReferenceEnvelope` handoffs between `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` and `M2`'s three `local_depth=0` liaisons, logging every hop to the auditable reference-only stage transcript.

## algorithm_steps

1. **Strict Pre-Routing Validation:** Call `assert_reference_only_envelope(envelope, bridge=bridge, verify_registered=(bridge is not None))`. Reject any raw dict, legacy `Message`, or raw-payload leak immediately before mutating bus state.
2. **Contact & Liaison Routing Decision:**
   - Advance `self._tick += 1` and stamp canonical `tick=self._tick` and `envelope_id=f"env_{self._tick:04d}_{sender}_to_{effective_receiver}"` via `dataclasses.replace(...)` if the incoming envelope had `tick == 0`.
   - If `envelope.sender_module == "operations_coordinating"` and `envelope.liaison is not None`: route directly to `envelope.receiver_module` (`routed_via = f"m2_liaison:{envelope.liaison}"`).
   - Else if `envelope.receiver_module in self.get_contacts(envelope.sender_module)` and `(force_direct or fused_urgency >= current_tau)`: route directly (`routed_via = "direct_contact"`).
   - Else (fallback to Coordinator `M2`): **NEVER** inject `"original_candidate"` into a raw side-channel dict! Instead, if `bridge` is present, write a lightweight `@rcg/ops/reroute/tick_{self._tick:04d}` node in `[0_5_0_0]` recording the reroute metadata and emit a new frozen `RCGReferenceEnvelope` targeting `receiver_module="operations_coordinating"`, `receiver_ref="@rcg/module/operations_coordinating"`, `control_ref=reroute_uri` (`routed_via = "fallback_m2"`).
3. **Final Post-Route Assertion & Enqueue:** Re-run `assert_reference_only_envelope(routed_env, bridge=bridge, verify_registered=(bridge is not None))`, append `routed_env` to `self.envelopes`, append to `self.envelope_inboxes[routed_env.receiver_module]`, and append a routing metadata record `{"envelope": routed_env.to_audit_dict(), "routed_via": routed_via}` to `self.routing_log`.
4. **Stage Transcript Export Compatibility:** `export_messages()` / `export_transcript()` writes `stage_messages.json` containing `"protocol_version": "rcg_reference_only_v1"` and strictly `RCGReferenceEnvelope.to_audit_dict()` records (zero `payload` or `plain_summary` prose fields), and renders human-readable `stage_messages_transcript.md` listing only tick, sender -> receiver, relation/intent, routed_via, and `@rcg/...` URIs.

## rcg_read_write_contract

- **Reads:** Optional `TwoRCGBridge` registration checks (`[0_5_0_0]`) and `DEFAULT_CONTACTS` / `ChronologyInertGate` `current_tau()` (Horizon-3 urgency gate remains inert `delta=0` until `min_chronology_runs` is met).
- **Writes:** On `fallback_m2` reroute with `bridge`, writes `@rcg/ops/reroute/tick_<n>` node into `[0_5_0_0]` before constructing the fallback `RCGReferenceEnvelope` (upholding Write-Before-Send even for bus reroutes!).

## edge_cases_and_invariants

- Guarantees `len(self.envelopes)` increases monotonically by `1` per valid call and `0` on any `ReferenceOnlyViolationError` (atomic failure — failed envelopes never enter inboxes or transcripts).
- Zero raw prose, code, tests, tracebacks, or ETA numbers ever appear in `self.envelopes`, `self.envelope_inboxes`, or `stage_messages.json`.

## design

```yaml
inputs:
  - name: self
    type: MindLogisticsBus
    description: "Deterministic inter-module logistics bus instance."
  - name: envelope
    type: RCGReferenceEnvelope
    description: "Pre-built reference-only envelope to validate and route."
  - name: bridge
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional TwoRCGBridge ([0_5_0_0]) for Write-Before-Send checks and fallback reroute @rcg/ops/* node registration."
  - name: urgency_llm
    type: float
    default: "0.85"
    kw_only: true
    description: "Optional bounded urgency scalar in [0.0, 1.0] for direct-contact vs. M2-fallback gating."
  - name: force_direct
    type: bool
    default: "False"
    kw_only: true
    description: "When True, bypasses urgency threshold for authorized direct contacts."
outputs:
  name: routed_envelope
  type: RCGReferenceEnvelope
  description: "The tick-stamped, validated RCGReferenceEnvelope enqueued into the effective receiver's inbox."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised before mutating bus state if envelope fails strict reference-only validation, Hub registration, or M3 ETA firewall checks."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Enforced both pre-routing and post-routing."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination
    name: m2_operations_coordination
    contract: "Dispatches through M2's three local_depth=0 liaisons (implementation_liaison, laboratory_liaison, delivery_liaison)."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`MindLogisticsBus.route_logistics_envelope`; compat `mind_logistics.py`).
