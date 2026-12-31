---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.M3ATwoPassOntologyPyramid

1. Verify `M3ATwoPassOntologyPyramid` clamps safety bounds cleanly and binds `ActiveRCGCircuit` plus `TwoRCGBridge`.
2. Verify all 4 core methods (`run_two_pass_planning`, `_expand_branch_pass1`, `_pass2_way_down`, `diagnose_node_failure_pyramid`) obey Write-Before-Send and Reference-Only envelope contracts.
3. Verify zero `M4` execution calls occur anywhere inside `M3ATwoPassOntologyPyramid`.
