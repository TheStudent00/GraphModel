---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope

1. All 7 folder-backed sub-nodes (`ReferenceOnlyViolationError`, `RCGReferenceEnvelope`, `normalize_rcg_uri`, `build_reference_envelope`, `normalize_module_id`, `strip_eta_from_text`, `strip_eta_from_payload`) pass their individual `CHECK_*.md` suites with zero `has_core: false` leaves.
2. Unit tests verify `RCGReferenceEnvelope` rejects raw prose, code strings, test suites, tracebacks, and ad-hoc dicts at construction and deserialization time.
3. `M1` entry and `M5` exit are the only documented and audited outer-door boundaries.
4. Importing `protocol.reference_envelope` standalone succeeds with zero circular-import errors (`dereference_and_validation` is imported lazily inside `build_reference_envelope` and `RCGReferenceEnvelope.from_audit_dict`).
