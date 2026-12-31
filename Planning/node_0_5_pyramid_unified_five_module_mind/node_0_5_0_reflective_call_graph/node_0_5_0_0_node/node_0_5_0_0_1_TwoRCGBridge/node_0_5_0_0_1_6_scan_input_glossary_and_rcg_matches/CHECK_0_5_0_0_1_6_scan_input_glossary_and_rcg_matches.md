---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.scan_input_glossary_and_rcg_matches.check
---

# CHECK 0_5_0_0_1_6 — scan_input_glossary_and_rcg_matches

1. Verify narrower scope `@rcg/scope_a` overrides `@rcg/global` inside `@rcg/scope_a` and `@rcg/scope_a/leaf`, while `@rcg/scope_b` receives only `@rcg/global` (`0` cross-scope leaks).
2. Verify falsified `WarmHeader` nodes never appear in `matched_node_ids`.
3. Verify data artifact symbols trigger `sym_bonus = 0.35` and explicit `@rcg/...` matches trigger `ref_bonus = 0.5`.
