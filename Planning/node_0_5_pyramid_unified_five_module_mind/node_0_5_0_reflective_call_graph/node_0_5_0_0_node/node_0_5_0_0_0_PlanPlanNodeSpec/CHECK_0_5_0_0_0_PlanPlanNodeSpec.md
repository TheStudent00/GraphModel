---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.PlanPlanNodeSpec.check
---

# CHECK 0_5_0_0_0 — PlanPlanNodeSpec

1. Verify `PlanPlanNodeSpec` defines all 19 fields with exact names, types, and defaults (`certainty_u=0.65`, `has_core=True`, `designation='grouping'`, `status='draft'`, `settled_by='project-lead'`).
2. Verify mutable default isolation: creating two instances and mutating `sub_node_ids` or `lab_verdicts` on one never mutates the other.
3. Verify the temporary Phase B ban raises `ValueError` when `has_core=False` or legacy `in_file=True` is passed.
