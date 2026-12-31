---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_rcg_uri.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_rcg_uri

1. Accepts canonical URIs across all Hub namespaces (`@rcg/input_analysis/data/sample_0`, `@rcg/ops/wave_1`, `@rcg/self/mind/run_01`, `@rcg/liaison/implementation_liaison`).
2. Raises `ReferenceOnlyViolationError(violation_code='RAW_PAYLOAD_IN_URI')` on `'@rcg/code/def foo(): pass'` and multi-line traceback strings.
3. Raises `ReferenceOnlyViolationError(violation_code='INVALID_RCG_URI')` on bare `'@rcg'`, `'@rcg/'`, `'@rcg/a/../b'`, empty segments `'@rcg//a'`, spaces, or strings > 256 characters.
