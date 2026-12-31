---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.all_refs.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.all_refs

1. Always places `target_ref` at index `0` and removes duplicate URIs present in both `target_ref` and `ref_ids` while preserving order.
2. Omits `control_ref` when `control_ref is None` or `include_control=False`, and includes `sender_ref`/`receiver_ref` only when `include_endpoints=True`.
