---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.resolve_module_identity.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.resolve_module_identity

1. All five main modules, three canonical liaisons, three compatibility aliases, and three sub-modules resolve to exact non-empty `'You are ...'` strings.
2. Dotted tags (`'input_analysis.service'`, `'code_implementation.node_design'`) resolve cleanly while unknown keys return `''`.
3. Every registered string in `CANONICAL_MODULE_IDENTITIES` passes `assert_lexical_purity`.
