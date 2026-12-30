---
id: graph_model.pyramid_unified_five_module_mind.m3c_test_author_pyramid.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.m3c_test_author_pyramid

1. **Node Scoping & Helper Coverage:** Verify `M3C` scopes each single-node test authoring pass to that node's logical spec handle(s) plus the `M1` apex (zero whole-spec fan-out) and emits executable `IO_CASES` for both top-level entrypoints and behavioral helper `sub_node`s.
2. **Raw `IO_CASES` Spec-Fidelity Inspection:** Inspect raw generated `IO_CASES` directly against the task specification to confirm accurate expected outputs, preserved compound tokens/identifiers, edge-case and error-class coverage, zero duplicate cases, and zero hallucinated expectations.
3. **Prompt Canon & Conflict Preservation:** Verify `0` `"summary"`/`"summarize"` and `0` internal jargon across all `M3C` prompts and mix instructions, and confirm unresolved `M3B`-vs-`M3C` disagreements emit explicit `CONFLICT_FLAGGED_M3B_VS_M3C` records rather than silently pruning failing tests.
