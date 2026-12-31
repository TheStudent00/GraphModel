---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid._expand_branch_pass1.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid._expand_branch_pass1

1. Unit test verifies that when `_expand_branch_pass1` proposes a `sub_node` whose name matches an existing top-level `co-node` or enclosing `super_node`, the redundant `sub_node` is dropped and NOT composite-renamed.
2. Verify a typed `depends_on` `RCGConnector` edge (`node_id -> existing_id`) is registered in `ActiveRCGCircuit` and `node.dependencies`.
3. Verify incomplete proposed signatures trigger `_repair_incomplete_entries` before returning.
