---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.dereference_envelope_bundle.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.dereference_envelope_bundle

1. Resolves `target_record`, `referenced_records`, `neighborhood_edges`, `propagated_context`, and `attention_gains` in memory with zero LLM/GPU calls (`dereference_latency_ms < 5.0` on mock Hub).
2. Calls `bridge.connector_registry.lookup_bindings_for_uri(target_ref)` FIRST before fallback connector accessors (`get_incident_edges`, `get_edges`, `edges_for`, dict, list/tuple) and slices `bridge.circuit.received_context` (`Dict[str, Any]` keyed by canonical `@rcg/...` URI).
3. Raises `ReferenceOnlyViolationError(violation_code='UNREGISTERED_RCG_REF')` if any URI in `target_ref` or `ref_ids` is absent from `TwoRCGBridge`.
4. Strips any ETA/budget keys from `control_state` whenever `envelope.receiver_module == 'code_builder'`.
