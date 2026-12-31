---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.compile_rcg1_planplan_tree
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: compile_rcg1_planplan_tree
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_4_m5_final_delivery/node_0_5_4_4_1_compile_rcg1_planplan_tree/CORE_0_5_4_4_1_compile_rcg1_planplan_tree.md
super_node:
    name: m5_final_delivery
    path: ../CORE_0_5_4_4_m5_final_delivery.md
sub_nodes: []
---

# CORE 0_5_4_4_1 — compile_rcg1_planplan_tree

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.compile_rcg1_planplan_tree
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m5_final_delivery](../CORE_0_5_4_4_m5_final_delivery.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministic zero-LLM compiler emitting permanent, model-agnostic `PlanPlan` `CORE_*.md`, `CHECK_*.md`, `PROGRESS.md`, and `DASHBOARD.md` archives from the settled Active `RCG`. Under the active ban on unfoldered leaves, every emitted node is folder-backed with zero `has_core: false` leaves, zero socio-familial terms, and passes `plan.sh check --strict` and `plan.sh hygiene --strict` with `0/0`.

## signature_and_data_shapes

```python
def compile_rcg1_planplan_tree(
    nodes: Sequence[PlanPlanNodeSpec],
    *,
    bridge: TwoRCGBridge,
    plan_subdir: str = "Planning",
    run_strict_gate: bool = True,
) -> Dict[str, Any]: ...
```

- **Input `nodes`:** Sequence of settled `PlanPlanNodeSpec` entries containing `node_id`, `name`, `level`, `designation`, `super_node_id`, `sub_node_ids`, `co_node_ids`, `definition`, `contract_signature`, `certainty_u`, and empirical `lab_verdicts`.
- **Return Dict:** `{"plan_dir": Path, "core_count": int, "check_count": int, "progress_count": int, "check_rc": int, "hygiene_rc": int, "commit_sha": str}`.

## rcg_reads_and_writes

- **Reads:** Dereferences settled `PlanPlanNodeSpec` records, `RCGConnectorRegistry` bindings, and `lab_verdicts` from `[0_5_0]`; validates `repo_root` and `origin` remote via `_find_git_repo_info`.
- **Writes:** Creates `node_<addr>_<name>/` directories under `bridge.archive_root / plan_subdir` (refusing to overwrite the host repository `Planning/` directory unless `GRAPHMODEL_ALLOW_REAL_PLANNING_WRITE=1`), emits `CORE_<addr>_<name>.md`, `CHECK_<addr>_<name>.md`, `PROGRESS.md`, `DASHBOARD.md`, and `.rcg1_<plan_subdir>_sidecar.json`, and commits `"rcg1_planplan_write"` onto `bridge.git_axis`.

## algorithm_and_branching

1. Validate exactly one root (`level == 0` and `super_node_id is None`) exists, every designation belongs to `_VALID_PLANPLAN_DESIGNATIONS`, and every node passes `rcg_ee.assert_lexical_purity`.
2. Assign deterministic hierarchical addresses (`"0"`, `"0_0"`, `"0_1"`, ...) top-down from `root_spec.sub_node_ids`.
3. Under the active ban on unfoldered leaves, materialize EVERY node (including atomic leaf functions/methods) as its own folder `node_<addr>_<name>/` containing `CORE_<addr>_<name>.md`, `CHECK_<addr>_<name>.md`, and `PROGRESS.md`.
4. Render frontmatter strictly with `sub_nodes` entries holding ONLY `name` and `path` (or `sub_nodes: []` on leaves with `*(none — leaf node)*` under `## sub_nodes`), exact integer `level`, repo-relative `node.path`, relative `super_node.path`, and `## design` YAML using only `DesignKeys.NODE_ALLOWED`.
5. Run `generate_dashboards.py` over `plan_dir` so every node folder carries an up-to-date deterministic `DASHBOARD.md`.
6. Persist `.rcg1_<plan_subdir>_sidecar.json` and, when `run_strict_gate=True` and `plan.sh` is available, execute `plan.sh check <plan_dir> --strict` and `plan.sh hygiene <plan_dir> --strict`, raising `RuntimeError` if either fails (`!= 0`).
7. Commit the verified archive to `bridge.git_axis` and return counts and exit codes.

## edge_cases_and_invariants

- **Zero `has_core: false` Leaves:** Every emitted node receives its own folder-backed `CORE`, `CHECK`, `PROGRESS`, and `DASHBOARD` triad; unfoldered inline-only leaf registers are strictly prohibited.
- **Anti-Duplicate Prose:** Each emitted `CORE_*.md` derives its prose from the node's own definition, signature, `co-node` contracts, and `Rung 0` evidence so `DuplicateProseCheck` stays at `0` warnings.
- **Host Repo Guard:** Writing into the live repository `Planning/` root is blocked by `PermissionError` unless explicitly unlocked via `GRAPHMODEL_ALLOW_REAL_PLANNING_WRITE=1`.

## design

```yaml
inputs:
  - name: nodes
    type: Sequence[PlanPlanNodeSpec]
    description: "Settled PlanPlanNodeSpec graph collected from Active RCG."
  - name: bridge
    type: TwoRCGBridge
    kw_only: true
    description: "Central Active RCG bridge providing archive_root, git_axis, and lexical checks."
  - name: plan_subdir
    type: str
    default: '"Planning"'
    kw_only: true
    description: "Relative archive subdirectory under bridge.archive_root."
  - name: run_strict_gate
    type: bool
    default: "True"
    kw_only: true
    description: "When True, enforces plan.sh check --strict and hygiene --strict 0/0 exit."
outputs:
  name: compile_result
  type: Dict[str, Any]
  description: "Archive path, file counts, strict check/hygiene exit codes, and git commit SHA."
raises:
  - type: PermissionError
    description: "Raised if target resolves to repository root Planning without explicit override."
  - type: RuntimeError
    description: "Raised if plan.sh check --strict or hygiene --strict returns non-zero."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: "TwoRCGBridge.write_rcg1_planplan_tree"
    description: "Shares RCG 1 disk serialization and sidecar persistence."
```

Phase B target: `Research/pyramid_graph_model/mind/m5_final_delivery.py` (`compile_rcg1_planplan_tree`; compat `TwoRCGBridge.write_rcg1_planplan_tree` + `planplan_rcg1_compiler.py`).
