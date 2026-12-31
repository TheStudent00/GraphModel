---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.extract_and_register_glossary_definitions.check
---

# CHECK 0_5_0_0_1_4 — extract_and_register_glossary_definitions

1. Verify all 8 pattern classes (`_PAT_SCOPED_OVERRIDE`, `_PAT_DEFINE_EXPLICIT`, `_PAT_WALRUS_DEF`, `_PAT_BOLD_COLON`, `_PAT_BACKTICK_DEF`, `_PAT_NL_DEF`, `_PAT_IDENT_COLON`, `_PAT_PY_SIG`) extract cleanly in `<1 ms`.
2. Verify `_SCANNER_STOP_LABELS` (`goal`, `section`, `example`, `url`, `defined terms`, `prior notes`, etc.), `@rcg*` terms, `http*` terms, `//` comments, and truncated trailing colons (`Heading:`) are strictly ignored.
3. Verify a Python signature line never overwrites an existing longer prose definition for the same term.
4. Verify re-running on text prefixed by `--- PRIOR NOTES & DEFINITIONS ---` returns `[]`.
