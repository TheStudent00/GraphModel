---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_rcg_uri.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_rcg_uri

1. Accepts canonical URIs across all Hub namespaces (`@rcg/input_analysis/data/sample_0`, `@rcg/ops/wave_1`, `@rcg/self/mind/run_01`, `@rcg/liaison/implementation_liaison`).
2. Checks `RAW_PAYLOAD_IN_URI` FIRST and raises `ReferenceOnlyViolationError(violation_code='RAW_PAYLOAD_IN_URI')` on control whitespace (`\n`, `\r`, `\t`) or embedded code/traceback/fenced-block markers (`Traceback`, `def `, `class `, `import `, `return `, `assert `, `AssertionError`, triple backticks).
3. Checks `INVALID_RCG_URI` NEXT and raises `ReferenceOnlyViolationError(violation_code='INVALID_RCG_URI')` on non-strings, plain internal ASCII spaces (`" "`) without raw payload markers, length `> 256`, missing `@rcg/` prefix, bare `@rcg`/`@rcg/`, empty segments (`//`), relative traversal (`.`/`..`), or characters failing `^@rcg(?:/[A-Za-z0-9_.-]+)+$`.
