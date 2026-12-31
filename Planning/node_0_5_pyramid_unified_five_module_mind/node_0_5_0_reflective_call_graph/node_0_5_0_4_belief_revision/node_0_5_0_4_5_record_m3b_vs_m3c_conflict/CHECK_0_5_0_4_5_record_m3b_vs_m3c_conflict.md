---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.record_m3b_vs_m3c_conflict.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.record_m3b_vs_m3c_conflict

1. **Conflict Node & `m3b_vs_m3c_conflict` Edge Integrity:** Simulate a non-crashing `AssertionError` between `M3B` code and `M3C` test (`test_source="m3c"`); assert returned report has `status == "CONFLICT_FLAGGED_M3B_VS_M3C"`, `m3c_test_excerpt` is preserved non-empty, `CONFLICT_FLAGGED_M3B_VS_M3C` node and `m3b_vs_m3c_conflict` connector edge exist in `ActiveRCGCircuit`, and `0` tests are silently deleted.
2. **Crash Exclusion:** Pass a `TypeError` failure into `is_non_crashing_value_mismatch`; assert `False` and empty conflict list.
