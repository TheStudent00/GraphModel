---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.write_rcg1_planplan_tree
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: write_rcg1_planplan_tree
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/node_0_5_0_0_1_0_write_rcg1_planplan_tree/CORE_0_5_0_0_1_0_write_rcg1_planplan_tree.md
super_node:
    name: TwoRCGBridge
    path: ../CORE_0_5_0_0_1_TwoRCGBridge.md
sub_nodes: []
---

# CORE 0_5_0_0_1_0 — write_rcg1_planplan_tree

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.write_rcg1_planplan_tree
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [TwoRCGBridge](../CORE_0_5_0_0_1_TwoRCGBridge.md)

## sub_nodes

*(none — leaf node)*

## definition

Persists a sequence of `PlanPlanNodeSpec` records into a strict folder-backed `RCG 1` `PlanPlan` directory tree (`CORE`/`CHECK`/`PROGRESS`/`DASHBOARD.md`), writes `.rcg1_<plan_subdir>_sidecar.json` with full epistemic metadata, enforces `_check_spec_purity`, resolves git root/remote via `_find_git_repo_info`, and commits a `rcg1_planplan_write` transition via `RCGGitTimeAxis`.

## rcg_reads_and_writes

- **Reads:** Input `nodes: Sequence[PlanPlanNodeSpec]`; `self.archive_root`, `self.remote_url`, `_REPO_ROOT`, `GRAPHMODEL_ALLOW_REAL_PLANNING_WRITE` env var, and `_find_git_repo_info(plan_dir, self.remote_url)`.
- **Writes (RCG 1 Disk):** Under `(self.archive_root / plan_subdir).resolve()`, creates deterministic folder tree `node_<addr>_<name>/` containing `CORE_<addr>_<name>.md` (root `CORE_0.md`), `CHECK_<addr>_<name>.md` (root `CHECK_0.md`), `PROGRESS.md`, and `DASHBOARD.md` (via `generate_dashboards.py` if present, else deterministic fallback); writes `self._sidecar_path(plan_subdir)` (`archive_root / f'.rcg1_{plan_subdir}_sidecar.json'`).
- **Writes (Git Axis):** Calls `self.git_axis.commit_stage_transition('rcg1_planplan_write', {'plan_subdir': plan_subdir, 'node_count': len(nodes)})` and updates `self.current_commit_sha`.

## algorithm_and_branching

1. **Root & Purity Validation:** Build `by_id = {n.node_id: n for n in nodes}`. Locate `roots = [n for n in nodes if n.level == 0 and n.super_node_id is None]`; if `len(roots) != 1`, raise `ValueError`. For every `n` in `nodes`: run `self._check_spec_purity(n)` (serializing `node_id`, `name`, `designation`, `definition`, `contract_signature`, `callable_profiles`, `negative_constraints`, `diagnoses` through `rcg_ee.assert_lexical_purity`); enforce the Phase B temporary ban (`has_core=True` and `not n.in_file`); validate `n.designation in _VALID_PLANPLAN_DESIGNATIONS`.
2. **Repo-Root Write Guard:** Resolve `plan_dir = (self.archive_root / plan_subdir).resolve()` and `real_repo_planning = (_REPO_ROOT / 'Planning').resolve()`. If `plan_dir == real_repo_planning` and `os.environ.get('GRAPHMODEL_ALLOW_REAL_PLANNING_WRITE') != '1'`, raise `PermissionError`.
3. **Deterministic Address Assignment:** Call `_find_git_repo_info(plan_dir, self.remote_url)` returning `(repo_root, repo_name, remote)`. Seed `addr_map[root_id] = '0'`, `folder_map[root_id] = plan_dir`, `core_map[root_id] = plan_dir / 'CORE_0.md'`, and recursively assign `s_addr = f'{p_addr}_{idx}'`, `s_dir = p_dir / f'node_{s_addr}_{s_spec.name}'`, and `core_map[sid] = s_dir / f'CORE_{s_addr}_{s_spec.name}.md'` for every `sub_node_id`.
4. **File Emission:** For each node, emit YAML frontmatter (`id`, `level`, `status`, `settled_by`, `designation`, `node.name`, `node.path` relative to `repo_root`, `node.repo`/`node.remote` on `level == 0`, `super_node`, `sub_nodes` with `name` + `path` only and ZERO `has_core: false`/`in_file: true`), followed by `# CORE <addr> — <name>`, `## sub_nodes`, `## super_node` (when `super_node_id` is set), `## definition`, and optional `## contract`. Assert lexical purity on every `CORE`, `CHECK`, and `PROGRESS` before writing.
5. **Dashboards, Sidecar & Git Commit:** Generate `DASHBOARD.md` per folder, dump sorted JSON sidecar (`plan_subdir` + `nodes` dict with all epistemic fields including `has_core`, `super_node_id`, `sub_node_ids`, `co_node_ids`, `certainty_u`, `verified_rung0`, `callable_profiles`, `partial_sub_nodes`, `negative_constraints`, `diagnoses`, `lab_verdicts`), and commit via `self.git_axis.commit_stage_transition`.

## edge_cases_and_invariants

- **Temporary `has_core=True` Ban:** Phase B rejects any `PlanPlanNodeSpec` with `has_core=False` (or legacy `in_file=True`) with `ValueError` so every node in the tree is folder-backed.
- **Repository Protection:** Never overwrites `_REPO_ROOT / 'Planning'` unless `GRAPHMODEL_ALLOW_REAL_PLANNING_WRITE == '1'`.
- **Lexical Purity Gate:** `_check_spec_purity` and per-file `rcg_ee.assert_lexical_purity` abort before any forbidden socio-familial or mortal term reaches disk.
- **Git Fallback:** `_find_git_repo_info` walks up from `start_dir.resolve()` to `.git`, gracefully returns `(None, '', explicit_remote.strip())` outside git repos, and bounds `git config --get remote.origin.url` to `timeout=3` seconds.

## design

```yaml
inputs:
  - name: nodes
    type: Sequence[PlanPlanNodeSpec]
    kind: positional_or_keyword
    description: "Complete rooted list/sequence of PlanPlanNodeSpec records to persist."
  - name: plan_subdir
    type: str
    default: "Planning"
    kind: positional_or_keyword
    description: "Subdirectory under archive_root where the RCG 1 tree is materialized."
outputs:
  name: plan_dir
  type: Path
  description: "Resolved path to the persisted RCG 1 PlanPlan root directory."
raises:
  - type: ValueError
    description: "Raised when root count != 1, designation is invalid, lexical purity fails, or has_core=False violates the Phase B ban."
  - type: PermissionError
    description: "Raised when targeting repo-root Planning without GRAPHMODEL_ALLOW_REAL_PLANNING_WRITE=1."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.PlanPlanNodeSpec
    name: PlanPlanNodeSpec
    contract: "Supplies validated folder-backed node specs and epistemic metadata."
```

```python
def write_rcg1_planplan_tree(
    self,
    nodes: Sequence[PlanPlanNodeSpec],
    plan_subdir: str = "Planning",
) -> Path:
    ...

@staticmethod
def _check_spec_purity(spec: PlanPlanNodeSpec) -> None: ...
def _sidecar_path(self, plan_subdir: str) -> Path: ...
def _find_git_repo_info(start_dir: Path, explicit_remote: str = "") -> Tuple[Optional[Path], str, str]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
