---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.route_logistics_envelope.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.route_logistics_envelope

1. Routes `M2` liaison envelopes directly to `M3`/`M4`/`M5`, stamps monotonic `tick`, and appends to `self.envelopes` and `self.envelope_inboxes[receiver]`.
2. Reroutes unauthorized non-contact hops (or low-urgency hops with `fused_urgency < gate.current_tau()`) to `operations_coordinating` (`M2`) via an `@rcg/ops/reroute/*` `control_ref` node registered via `bridge.register_ops_reroute_node(reroute_uri, metadata)` FIRST before fallbacks (`register_ops_node`, `register_node`, `write_node`), instead of mutating a raw payload dict.
3. Leaves `self.envelopes`, `self._tick`, and `self.routing_log` completely unchanged (atomic rollback) when `assert_reference_only_envelope` raises `ReferenceOnlyViolationError`.
4. Exported `stage_messages.json` passes `audit_envelope_transcript(..., strict=True)` with `0` violations.
