---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.dereference_envelope_bundle
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: dereference_envelope_bundle
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_2_dereference_envelope_bundle/CORE_0_5_1_1_2_dereference_envelope_bundle.md
super_node:
    name: dereference_and_validation
    path: ../CORE_0_5_1_1_dereference_and_validation.md
sub_nodes: []
---

# CORE 0_5_1_1_2 — dereference_envelope_bundle

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.dereference_envelope_bundle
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

`O(1)` in-memory Dereference-on-Read gateway that validates an incoming `RCGReferenceEnvelope`, resolves all referenced `@rcg/...` URIs through `TwoRCGBridge.dereference_rcg_refs`, and pulls live 48-layer KV handles, `1`-hop connectors, propagated `received_context`, and `4D` KV attention gains.

## algorithm_steps

1. Record `t0 = time.perf_counter()`.
2. Validate `envelope` via `assert_reference_only_envelope(envelope, bridge=bridge, verify_registered=verify_registered)`.
3. Extract `content_refs = envelope.all_refs(include_control=False, include_endpoints=False)`.
4. Call `resolved_map = bridge.dereference_rcg_refs(content_refs)` (`[0_5_0_0]`) — pure in-memory dictionary & KV-handle lookup (`O(|content_refs|)`, zero GPU forward passes, zero LLM calls).
5. Look up `target_record = resolved_map[envelope.target_ref]`; if absent, raise `ReferenceOnlyViolationError(violation_code="UNREGISTERED_RCG_REF", offending_field="target_ref", offending_value_preview=envelope.target_ref)`.
6. Pull `1`-hop typed `RCGConnector` bindings for `envelope.target_ref` from `bridge.connector_registry` (`[0_5_0_1]`), preferring `registry.lookup_bindings_for_uri(target_ref)` FIRST (before fallbacks `get_incident_edges`, `get_edges`, `edges_for`, dict lookup, or list/tuple scan), and convert to immutable `tuple(edges)`.
7. Pull multi-hop propagated `received_context` for `envelope.target_ref` (and supporting `content_refs`) from `bridge.circuit.received_context` (`[0_5_0_2]` `ActiveRCGCircuit.received_context`, exact per-URI dict shape `Dict[str, Any]` mapping canonical `@rcg/...` URI -> propagated context dict/record), falling back to `{}` if absent or if no propagation round has yet targeted those URIs.
8. Compute or read per-URI `4D` KV `attention_gain_v1` floats from `[0_5_0_3]` (`certainty_to_attention_gain` over each resolved record's 7-signal certainty score).
9. If `envelope.control_ref is not None`: resolve `ctrl = bridge.dereference_rcg_refs((envelope.control_ref,)).get(envelope.control_ref)`; if `envelope.receiver_module == "code_builder"`, recursively strip any ETA/budget keys via `strip_eta_from_payload(ctrl)` so hidden budgets never leak even indirectly through a shared `@rcg/ops/*` node.
10. Return `DereferencedEnvelopeBundle(...)` with `dereference_latency_ms = (time.perf_counter() - t0) * 1000.0`.

## rcg_read_write_contract

- **Reads:** `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`), `bridge.connector_registry.lookup_bindings_for_uri(target_ref)` FIRST before fallbacks (`[0_5_0_1]`), `bridge.circuit.received_context` (`Dict[str, Any]` mapping canonical `@rcg/...` URI -> propagated context dict/record, `[0_5_0_2]`), and `[0_5_0_3]` certainty attention gains.
- **Writes:** Strictly read-only (zero mutations to `RCG 1`, `RCG 2`, or `ActiveRCGCircuit`).

## edge_cases_and_invariants

- Zero GPU inference and zero LLM calls; typical latency `< 1 ms` for `<= 32` referenced URIs.
- Always preserves `M3` ETA isolation both on URI names (`assert_reference_only_envelope`) and on dereferenced `control_state` contents.

## design

```yaml
inputs:
  - name: envelope
    type: RCGReferenceEnvelope
    description: "Incoming validated reference-only handoff envelope."
  - name: bridge
    type: Any
    description: "Active TwoRCGBridge ([0_5_0_0]) holding RCG 1 specs, RCG 2 KV handles, connector_registry, and circuit."
  - name: verify_registered
    type: bool
    default: "True"
    kw_only: true
    description: "Enforces that every referenced URI resolves in bridge before returning."
outputs:
  name: bundle
  type: DereferencedEnvelopeBundle
  description: "Immutable local read-view of live KV handles, neighborhoods, propagated received_context, and 4D attention gains."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if envelope fails strict validation or any referenced URI is missing from bridge."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: "Delegates O(1) URI resolution to TwoRCGBridge.dereference_rcg_refs."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Reads propagated circuit.received_context for target_ref and referenced nodes."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
    name: certainty
    contract: "Maps resolved node certainty scores to 4D KV attention_gain_v1 log-gains."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`dereference_envelope_bundle`).
