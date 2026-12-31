---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope

1. Returns a valid `RCGReferenceEnvelope` unchanged in `< 0.1 ms` with zero LLM/GPU calls.
2. Rejects raw dicts containing `payload`, `code`, `traceback`, `io_cases`, or `plain_summary` with `FORBIDDEN_PAYLOAD_KEY`, and rejects legacy `mind_logistics.Message` instances with `NON_ENVELOPE_OBJECT`.
3. Rejects `control_ref` outside `@rcg/ops/*` (`INVALID_RCG_URI`), rejects `@rcg/ops/eta_build` targeted at `code_builder` (`ETA_FIREWALL_VIOLATION`), and rejects unregistered URIs when `bridge` is provided (`UNREGISTERED_RCG_REF`).
4. Rejects unknown `outer_door_context='m3_shortcut'` with `OUTER_DOOR_MISUSE`.
