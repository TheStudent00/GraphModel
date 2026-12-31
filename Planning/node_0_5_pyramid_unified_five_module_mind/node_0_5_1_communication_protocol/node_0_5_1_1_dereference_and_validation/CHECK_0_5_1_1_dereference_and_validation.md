---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation

1. **Strict Reference-Only Enforcement Gate:** Unit tests and live runs verify `assert_reference_only_envelope` accepts valid `@rcg/...` `RCGReferenceEnvelope` packets and raises loudly on any raw prose, code, test, traceback, or side-channel dict leak.
2. **Envelope Transcript Audit Gate:** Directly inspect `stage_messages.json` and `stage_messages_transcript.md` on every live run via `audit_envelope_transcript` to confirm `0` raw-payload leaks and `0` held-out test leaks across `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5`.
