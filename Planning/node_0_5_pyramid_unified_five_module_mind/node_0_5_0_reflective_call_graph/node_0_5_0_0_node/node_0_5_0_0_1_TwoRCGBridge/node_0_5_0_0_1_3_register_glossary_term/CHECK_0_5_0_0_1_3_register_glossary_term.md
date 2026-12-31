---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.register_glossary_term.check
---

# CHECK 0_5_0_0_1_3 — register_glossary_term

1. Verify registering a term under `@rcg/scope_a` leaves `@rcg/global` in `bridge.epistemic.glossary_terms` intact.
2. Verify repeated calls with the same `(term.lower(), scope, definition)` and live backend execute `0` extra `encode_batch` calls.
3. Verify empty `term` or `definition` or forbidden lexical tokens raise `ValueError`.
