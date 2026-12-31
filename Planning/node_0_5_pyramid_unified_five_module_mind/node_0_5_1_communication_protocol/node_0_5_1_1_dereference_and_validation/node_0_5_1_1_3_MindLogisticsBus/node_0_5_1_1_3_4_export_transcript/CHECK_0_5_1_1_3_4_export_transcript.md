---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.export_transcript.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.export_transcript

1. Renders deterministic markdown containing only ticks, canonical modules, relation/intent tokens, `routed_via`, `@rcg/...` URIs, and `Outer Door Events`.
2. When `md_path` is provided, writes UTF-8 markdown that passes `audit_envelope_transcript(..., md_path=md_path, strict=True)` with zero leaks.
