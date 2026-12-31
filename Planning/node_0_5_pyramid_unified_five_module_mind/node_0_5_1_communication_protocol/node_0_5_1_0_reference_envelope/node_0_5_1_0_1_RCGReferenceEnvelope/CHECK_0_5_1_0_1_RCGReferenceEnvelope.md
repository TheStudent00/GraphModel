---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope

1. Frozen + slotted dataclass blocks post-construction attribute mutation (`FrozenInstanceError`) and blocks dynamic attribute injection (`AttributeError` / `TypeError` on `env.payload = {}`).
2. `__post_init__` rejects non-tuple `ref_ids` (e.g., mutable list or bare string) and rejects negative or boolean `tick`.
3. All three sub-node methods (`all_refs`, `to_audit_dict`, `from_audit_dict`) pass their respective leaf checks.
