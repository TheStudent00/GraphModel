---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.route_logistics_envelope
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: route_logistics_envelope
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_3_MindLogisticsBus/node_0_5_1_1_3_0_route_logistics_envelope/CORE_0_5_1_1_3_0_route_logistics_envelope.md
super_node:
    name: MindLogisticsBus
    path: ../CORE_0_5_1_1_3_MindLogisticsBus.md
sub_nodes: []
---

# CORE 0_5_1_1_3_0 — route_logistics_envelope

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.route_logistics_envelope
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [MindLogisticsBus](../CORE_0_5_1_1_3_MindLogisticsBus.md)

## sub_nodes

*(none yet)*

## definition

`MindLogisticsBus` method validating and routing strict `RCGReferenceEnvelope` handoffs between `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` and `M2`'s three `local_depth=0` liaisons, logging every hop to the auditable reference-only stage transcript.

## algorithm_steps

1. **Strict Pre-Routing Validation:** Call `assert_reference_only_envelope(envelope, bridge=bridge, verify_registered=(bridge is not None))`. Reject any raw dict, legacy `Message`, or raw-payload leak immediately before mutating bus state.
2. **Tick & Chronology Urgency Threshold Evaluation:**
   - Compute `next_tick = self._tick + 1` and `stamped_tick = validated.tick if validated.tick > self._tick else next_tick`.
   - Read `current_tau = float(self.gate.current_tau())` and `fused_urgency = float(urgency_llm)` (Phase B bridge to Horizon-3 urgency gate).
3. **Contact & Liaison Routing Decision:**
   - If `validated.sender_module == "operations_coordinating"` and `validated.liaison is not None`: route directly to `validated.receiver_module` (`routed_via = f"m2_liaison:{validated.liaison}"`).
   - Else if `validated.receiver_module in self.get_contacts(validated.sender_module)` and `(force_direct or fused_urgency >= current_tau)`: route directly (`routed_via = "direct_contact"`).
   - Else (fallback to Coordinator `M2`): **NEVER** inject `"original_candidate"` into a raw side-channel dict! Instead, set `effective_receiver = "operations_coordinating"`, `effective_receiver_ref = "@rcg/module/operations_coordinating"`, `effective_liaison = None`, `reroute_uri = f"@rcg/ops/reroute/tick_{stamped_tick:04d}"`. If `bridge` is present, call `_register_reroute_node(bridge, reroute_uri, {"kind": "ops_reroute", "intended_receiver": validated.receiver_module, "sender_module": validated.sender_module, "tick": stamped_tick})`, which prefers `bridge.register_ops_reroute_node(reroute_uri, metadata)` FIRST (before fallbacks `register_ops_node`, `register_node`, `write_node`), and set `effective_control_ref = reroute_uri` (`routed_via = "fallback_m2"`).
4. **Envelope Stamping & Post-Route Assertion:** Stamp `envelope_id = f"env_{stamped_tick:04d}_{validated.sender_module}_to_{effective_receiver}"` (if `validated.tick == 0`, `stamped_tick != validated.tick`, or `routed_via == "fallback_m2"`) via `dataclasses.replace(...)`. Re-run `assert_reference_only_envelope(routed_env, bridge=bridge, verify_registered=(bridge is not None))`.
5. **Atomic Commit:** Only after BOTH pre- and post-route validation succeed, update `self._tick = stamped_tick`, append `routed_env` to `self.envelopes`, append to `self.envelope_inboxes.setdefault(routed_env.receiver_module, [])`, and append `{"envelope": routed_env.to_audit_dict(), "routed_via": routed_via}` to `self.routing_log`.

## rcg_read_write_contract

- **Reads:** Optional `TwoRCGBridge` registration checks (`[0_5_0_0]`) and `self.contacts` (`DEFAULT_CONTACTS`) / `self.gate.current_tau()` (`ChronologyInertGate`, inert `delta=0.0` until `min_chronology_runs` is met).
- **Writes:** On `fallback_m2` reroute with `bridge`, writes `@rcg/ops/reroute/tick_<n>` node into `[0_5_0_0]` via `bridge.register_ops_reroute_node(reroute_uri, metadata)` FIRST (before fallbacks `register_ops_node`, `register_node`, `write_node`) prior to constructing the fallback `RCGReferenceEnvelope` (upholding Write-Before-Send even for bus reroutes).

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
    description: "Optional TwoRCGBridge ([0_5_0_0]) for Write-Before-Send checks and fallback reroute @rcg/ops/* node registration via register_ops_reroute_node."
  - name: urgency_llm
    type: float
    default: "0.85"
    kw_only: true
    description: "Optional bounded urgency scalar in [0.0, 1.0] (fused_urgency = float(urgency_llm)) for direct-contact vs. M2-fallback gating."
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
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.ChronologyInertGate
    name: ChronologyInertGate
    contract: "Supplies current_tau() threshold compared against fused_urgency."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination
    name: m2_operations_coordination
    contract: "Dispatches through M2's three local_depth=0 liaisons (implementation_liaison, laboratory_liaison, delivery_liaison)."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`MindLogisticsBus.route_logistics_envelope`; compat `mind_logistics.py`).
