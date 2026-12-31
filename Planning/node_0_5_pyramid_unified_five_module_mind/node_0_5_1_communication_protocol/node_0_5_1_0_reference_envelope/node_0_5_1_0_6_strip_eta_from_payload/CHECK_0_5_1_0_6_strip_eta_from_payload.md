---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.strip_eta_from_payload.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.strip_eta_from_payload

1. Removes dictionary keys matching `_ETA_REF_SEGMENT_RE` at arbitrary nesting depth across dicts, lists, and tuples.
2. Scrubs ETA/budget phrases inside string leaf values via `strip_eta_from_text`.
3. Leaves the original input dictionary/container completely unmutated.
