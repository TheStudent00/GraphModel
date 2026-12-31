---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.load_rcg1_planplan_tree.check
---

# CHECK 0_5_0_0_1_1 — load_rcg1_planplan_tree

1. Verify round-trip `write_rcg1_planplan_tree` -> `load_rcg1_planplan_tree` preserves all 19 `PlanPlanNodeSpec` fields.
2. Verify `_parse_simple_frontmatter` parses nested `node`, `super_node`, `sub_nodes` list-of-dicts, `[]`, `null`, integers, and booleans without PyYAML.
3. Verify loading works when `.rcg1_<plan_subdir>_sidecar.json` is absent (hydrating `definition` from `## definition`) and migrates legacy `in_file` entries cleanly.
