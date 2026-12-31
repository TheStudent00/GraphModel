---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.audit_envelope_transcript.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.audit_envelope_transcript

1. Returns `passed=True`, `violation_count=0`, `eta_leak_count=0`, `held_out_leak_count=0` on clean `rcg_reference_only_v1` transcripts.
2. Detects and flags a single injected raw `payload` dict, raw Python `def ` snippet, or `Traceback` line in either `stage_messages.json` or `stage_messages_transcript.md`, and raises `ReferenceOnlyViolationError(violation_code='TRANSCRIPT_LEAK')` when `strict=True`.
3. Detects any `held_out_patterns` occurrence (`held_out_leak_count >= 1`) and any unauthorized `outer_door_events` label outside `('m1_entry', 'm5_exit')`.
