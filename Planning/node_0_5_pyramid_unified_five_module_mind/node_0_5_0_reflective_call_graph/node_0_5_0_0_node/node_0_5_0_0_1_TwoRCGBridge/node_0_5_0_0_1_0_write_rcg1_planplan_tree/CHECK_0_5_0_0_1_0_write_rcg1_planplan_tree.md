---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.write_rcg1_planplan_tree.check
---

# CHECK 0_5_0_0_1_0 — write_rcg1_planplan_tree

1. Verify `write_rcg1_planplan_tree` writes `CORE_0.md`, `CHECK_0.md`, `PROGRESS.md`, `DASHBOARD.md`, deterministic `node_<addr>_<name>/` folders, and `.rcg1_<plan_subdir>_sidecar.json`.
2. Assert `ValueError` is raised when root count != 1, `designation not in _VALID_PLANPLAN_DESIGNATIONS`, `has_core=False`/`in_file=True` (during Phase B ban), or `rcg_ee.assert_lexical_purity` detects a forbidden term.
3. Assert `PermissionError` is raised if `plan_dir == (_REPO_ROOT / 'Planning').resolve()` without `GRAPHMODEL_ALLOW_REAL_PLANNING_WRITE=1`.
4. Assert `self.current_commit_sha` advances via `git_axis.commit_stage_transition('rcg1_planplan_write', ...)`.
