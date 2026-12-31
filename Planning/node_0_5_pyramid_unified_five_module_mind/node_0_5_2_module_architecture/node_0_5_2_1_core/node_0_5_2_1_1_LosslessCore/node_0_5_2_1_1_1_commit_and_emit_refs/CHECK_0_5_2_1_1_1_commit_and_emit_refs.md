---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.core.LosslessCore.commit_and_emit_refs.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.core.LosslessCore.commit_and_emit_refs

1. Every `@rcg/...` URI in the returned envelope resolves immediately via `bridge.dereference_rcg_refs`.
2. Attempting to emit a non-`@rcg/` string or raw payload fails loudly via `assert_reference_only_envelope`.
3. Typed `connector_edges` are visible in `ActiveRCGCircuit` before the envelope is returned.
