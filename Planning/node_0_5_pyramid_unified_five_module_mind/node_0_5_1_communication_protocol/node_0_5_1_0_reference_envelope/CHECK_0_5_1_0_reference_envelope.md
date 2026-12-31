---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope

1. **Uniform Envelope Schema Gate:** Unit tests verify `build_reference_envelope` produces valid `RCGReferenceEnvelope` instances carrying strictly `@rcg/...` identifiers and rejected non-`@rcg/` targets.
2. **Write-Before-Send & Two-Outer-Door Boundary Gate:** Static and runtime checks verify no internal route bypasses Write-Before-Send except `M1` raw input ingestion and `M5` final compiled artifact emission.
