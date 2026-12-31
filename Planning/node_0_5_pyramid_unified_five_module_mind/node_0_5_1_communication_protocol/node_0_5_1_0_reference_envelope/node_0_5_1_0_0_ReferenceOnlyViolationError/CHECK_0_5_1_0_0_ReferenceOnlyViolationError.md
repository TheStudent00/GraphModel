---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.ReferenceOnlyViolationError.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.ReferenceOnlyViolationError

1. `issubclass(ReferenceOnlyViolationError, ValueError)` holds so callers catching `ValueError` or `ReferenceOnlyViolationError` handle violations deterministically.
2. All 13 closed `VIOLATION_CODES` are exported as module constants and accepted by `__init__`; an unregistered code raises `ValueError`.
3. Formatted exception string begins with `[{violation_code}] ` and preserves all 6 structured attributes.
