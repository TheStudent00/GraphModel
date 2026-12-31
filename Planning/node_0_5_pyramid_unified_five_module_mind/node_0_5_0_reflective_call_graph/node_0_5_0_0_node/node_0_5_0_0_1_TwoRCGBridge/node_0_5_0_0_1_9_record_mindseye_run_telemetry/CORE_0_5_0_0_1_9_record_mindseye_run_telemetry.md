---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.record_mindseye_run_telemetry
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: record_mindseye_run_telemetry
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/node_0_5_0_0_1_9_record_mindseye_run_telemetry/CORE_0_5_0_0_1_9_record_mindseye_run_telemetry.md
super_node:
    name: TwoRCGBridge
    path: ../CORE_0_5_0_0_1_TwoRCGBridge.md
sub_nodes: []
---

# CORE 0_5_0_0_1_9 — record_mindseye_run_telemetry

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.record_mindseye_run_telemetry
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

Evaluates projected vs. actual execution budgets and retry-waste metrics via `MindsEyeMetaLedger`, records run comparisons and component version hashes (populated by `register_self_mind_subgraph` under `@rcg/self/mind/*`) into `.mindseye/meta_runs.jsonl`, and tracks `actual_nodes_built`, `actual_repair_rounds`, `copy_inertia_strikes`, `false_pass_reworks`, `repeated_node_failures`, `pass_rate`, and `repair_efficiency`.

## rcg_reads_and_writes

- **Reads:** `self._self_mind_registry.get('component_versions', {})`, `self.current_commit_sha`, `projected_ledger` (`eta_build`, `eta_debug`, `buffer`), and runtime counters (`actual_nodes_built`, `actual_repair_rounds`, `copy_inertia_strikes`, `false_pass_reworks`, `repeated_node_failures`, `wall_time_s`, `pass_rate`, `repair_efficiency`, `changed_components`).
- **Writes (Self-Model & Ledger):** `register_self_mind_subgraph` registers `@rcg/self/mind` + organ `sub_nodes` in `self.circuit` and updates `self._self_mind_registry`; `record_mindseye_run_telemetry` appends JSONL records to `archive_root / '.mindseye' / 'meta_runs.jsonl'`.

## algorithm_and_branching

1. **Self-Mind Registry Alignment:** Ensure `register_self_mind_subgraph(backend=..., custom_variants=...)` can register `@rcg/self/mind/*` organs (`register_self_mind_nodes_in_rcg`) with SHA-256 source hashes and `self.current_commit_sha`, caching `self._self_mind_registry`.
2. **ETA vs. Inefficiency Attribution:** Call `eta_eval = self.meta_ledger.evaluate_eta_and_efficiency(projected_ledger, actual_nodes_built=..., actual_repair_rounds=..., copy_inertia_strikes=..., false_pass_reworks=..., repeated_node_failures=..., wall_time_s=...)`. Computes `wasted_retry_steps = copy_inertia_strikes + false_pass_reworks + repeated_node_failures` and classifies the run into `ON_TARGET`, `ETA_MISCALIBRATION`, `EXECUTION_INEFFICIENCY`, or `MIXED_DRIFT`.
3. **Upgrade Comparison & Persistence:** Extract `comp_vers = dict(self._self_mind_registry.get('component_versions', {}))` and call `self.meta_ledger.record_run_and_compare_upgrades(run_id=run_id, rcg_commit_sha=self.current_commit_sha, component_versions=comp_vers, pass_rate=pass_rate, repair_efficiency=repair_efficiency, eta_eval=eta_eval, changed_components=changed_components)`.

## edge_cases_and_invariants

- **Empty Self-Mind Registry Fallback:** If `register_self_mind_subgraph` has not been called yet, `comp_vers` gracefully defaults to `{}` without raising `KeyError`.
- **Non-Negative Counter Clamping:** `evaluate_eta_and_efficiency` clamps negative `actual_nodes_built`, `actual_repair_rounds`, and strike counts to `0` and prevents division-by-zero in `eta_accuracy_ratio` / `waste_ratio`.
- **Causal Attribution Separation:** `M2` ETA miscalibration (`wasted_retry_steps == 0` and `actual_total_steps > projected_total`) is never conflated with `M3`/`M4` execution inefficiency (`wasted_retry_steps > 0`).

## design

```yaml
inputs:
  - name: run_id
    type: str
    kw_only: true
    kind: kw_only
    description: "Unique run identifier recorded in .mindseye/meta_runs.jsonl."
  - name: projected_ledger
    type: Dict[str, Any]
    kw_only: true
    kind: kw_only
    description: "Projected budget dict containing eta_build, eta_debug, and buffer."
  - name: actual_nodes_built
    type: int
    kw_only: true
    kind: kw_only
    description: "Observed count of nodes built during the run."
  - name: actual_repair_rounds
    type: int
    kw_only: true
    kind: kw_only
    description: "Observed count of repair rounds executed."
  - name: copy_inertia_strikes
    type: int
    default: 0
    kw_only: true
    kind: kw_only
    description: "Count of copy-inertia strike events detected."
  - name: false_pass_reworks
    type: int
    default: 0
    kw_only: true
    kind: kw_only
    description: "Count of false-pass rework cycles."
  - name: repeated_node_failures
    type: int
    default: 0
    kw_only: true
    kind: kw_only
    description: "Count of repeated failures on the same node."
  - name: wall_time_s
    type: float
    default: 0.0
    kw_only: true
    kind: kw_only
    description: "Total run wall-clock duration in seconds."
  - name: pass_rate
    type: float
    default: 1.0
    kw_only: true
    kind: kw_only
    description: "Observed behavioral verification pass rate in [0.0, 1.0]."
  - name: repair_efficiency
    type: float
    default: 1.0
    kw_only: true
    kind: kw_only
    description: "Observed repair efficiency metric."
  - name: changed_components
    type: Optional[Sequence[str]]
    default: null
    kw_only: true
    kind: kw_only
    description: "Optional list of @rcg/self/mind/* component IDs modified for upgrade comparison."
outputs:
  name: telemetry_record
  type: Dict[str, Any]
  description: "Recorded MindsEye ledger entry with classification, component_versions, and upgrade deltas."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery
    name: m5_final_delivery
    contract: "Submits final run outcomes to record_mindseye_run_telemetry at M5 exit."
```

```python
def record_mindseye_run_telemetry(
    self,
    *,
    run_id: str,
    projected_ledger: Dict[str, Any],
    actual_nodes_built: int,
    actual_repair_rounds: int,
    copy_inertia_strikes: int = 0,
    false_pass_reworks: int = 0,
    repeated_node_failures: int = 0,
    wall_time_s: float = 0.0,
    pass_rate: float = 1.0,
    repair_efficiency: float = 1.0,
    changed_components: Optional[Sequence[str]] = None,
) -> Dict[str, Any]: ...

def register_self_mind_subgraph(
    self,
    backend: Any = None,
    custom_variants: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
