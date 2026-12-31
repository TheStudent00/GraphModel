---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation

1. All 5 folder-backed sub-nodes (`assert_reference_only_envelope`, `DereferencedEnvelopeBundle`, `dereference_envelope_bundle`, `route_logistics_envelope`, `audit_envelope_transcript`) pass their individual `CHECK_*.md` suites with zero `has_core: false` leaves.
2. Every inter-module hop recorded in `stage_messages.json` passes `audit_envelope_transcript(..., strict=True)` with `0` raw-payload leaks, `0` ETA leaks, and `0` held-out test leaks.
3. Dereferencing stays strictly `O(1)` in memory per URI (`0` GPU forward passes, `0` LLM calls).
