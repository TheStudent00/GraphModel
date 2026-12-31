---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.M5FinalDeliveryModule.record_mindseye_telemetry
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: record_mindseye_telemetry
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_4_m5_final_delivery/node_0_5_4_4_0_M5FinalDeliveryModule/node_0_5_4_4_0_1_record_mindseye_telemetry/CORE_0_5_4_4_0_1_record_mindseye_telemetry.md
super_node:
    name: M5FinalDeliveryModule
    path: ../CORE_0_5_4_4_0_M5FinalDeliveryModule.md
sub_nodes: []
---

# CORE 0_5_4_4_0_1 — record_mindseye_telemetry

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.M5FinalDeliveryModule.record_mindseye_telemetry
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M5FinalDeliveryModule](../CORE_0_5_4_4_0_M5FinalDeliveryModule.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministically records `RCGGitTimeAxis` stage commits, SHA-256 component and clone/variant identities, and `MindsEyeMetaLedger` attribution (`ON_TARGET`, `ETA_MISCALIBRATION`, `EXECUTION_INEFFICIENCY`, or `MIXED_DRIFT`) plus multi-commit upgrade verdicts (`BASELINE_ESTABLISHED`, `IMPROVED`, `NON_REGRESSING`, `REGRESSED`) into `@rcg/self/mind/*` nodes in `[0_5_0]` with zero LLM calls.

## signature_and_data_shapes

```python
def record_mindseye_telemetry(
    self,
    *,
    bridge: TwoRCGBridge,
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
    active_clones_or_variants: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]: ...
```

- **`eta_eval` Output Dict:** `classification`, `projected_eta_build`, `projected_eta_debug`, `projected_buffer`, `projected_total`, `actual_nodes_built`, `actual_repair_rounds`, `actual_total_steps`, `wasted_retry_steps`, `eta_accuracy_ratio`, `waste_ratio`, and `per_component_attribution` (`m2_eta_model`, `m3b_synthesis`, `m4_verification`).
- **Ledger Append Record (`.mindseye/meta_runs.jsonl`):** Appends `run_id`, `timestamp_utc`, `rcg_commit_sha`, `component_versions`, `pass_rate`, `repair_efficiency`, `eta_eval`, `changed_components`, `upgrade_verdict`, and `deltas`.

## rcg_reads_and_writes

- **Reads:** Computes live SHA-256 digests over `_MIND_ORGAN_FILES` (`m1`..`m5`, `m3a`..`m3c`, `rcg_input_certainty`), reads prior run entries from `.mindseye/meta_runs.jsonl`, and reads `bridge.git_axis` commit history (`list_git_timeline`).
- **Writes:** Commits stage transition `"m5_done"` via `RCGGitTimeAxis.commit_stage_transition` (updating `.mindseye/head_stage.json`), registers `@rcg/self/mind/*` and `@rcg/self/mind/variant/*` nodes (`PlanPlanNodeSpec`, `certainty_u=1.0`, `status="solved"`) in `bridge.circuit` with `sub_node_of` edges from `@rcg/self/mind`, and appends the run entry to `.mindseye/meta_runs.jsonl`.

## algorithm_and_branching

1. Ensure `.git` timeline exists via `ensure_git_repo(bridge.archive_root)` (configuring `.gitignore` for `*.pt`, `*.bin`, `*.safetensors`, `__pycache__/`, `*.pyc`, `.pytest_cache/`) and commit the current stage transition (`rcg-stage: m5_done`) after `rcg_ee.assert_lexical_purity` verification.
2. Execute `register_self_mind_nodes_in_rcg(bridge, active_clones_or_variants=..., current_commit_sha=...)` to compute SHA-256 file hashes for every Mind organ and register `@rcg/self/mind/*` nodes in `ActiveRCGCircuit`.
3. Compute `projected_total = eta_build + eta_debug + buffer`, `actual_total_steps = nodes_built + repairs`, and `wasted_retry_steps = copy_inertia_strikes + false_pass_reworks + repeated_node_failures`.
4. Classify run efficiency:
   - `actual_total_steps <= projected_total and wasted_retry_steps == 0` -> `ON_TARGET`
   - `wasted_retry_steps == 0 and actual_total_steps > projected_total` -> `ETA_MISCALIBRATION`
   - `wasted_retry_steps > 0 and nodes_built <= eta_build + buffer` -> `EXECUTION_INEFFICIENCY`
   - Otherwise -> `MIXED_DRIFT`.
5. Compare `(pass_rate, repair_efficiency, waste_ratio)` against the previous JSONL entry to stamp `BASELINE_ESTABLISHED`, `REGRESSED`, `IMPROVED`, or `NON_REGRESSING`, append to `.mindseye/meta_runs.jsonl`, and return the telemetry report dict.

## edge_cases_and_invariants

- **Zero-LLM Attribution:** All SHA-256 hashing, git commits, ETA vs. execution attribution, and regression comparisons are strictly deterministic (`m5_llm_calls == 0`).
- **Missing Organ File Safety:** If a component file is absent on disk during a partial test environment, `_file_sha256` records `"missing"` cleanly rather than crashing telemetry.
- **Lexical Purity Gate:** Every stage label, metadata JSON blob, and `@rcg/self/mind/*` node definition passes `rcg_ee.assert_lexical_purity` before git commit or circuit insertion.

## design

```yaml
inputs:
  - name: self
    type: M5FinalDeliveryModule
    description: "M5 final delivery module instance."
  - name: bridge
    type: TwoRCGBridge
    kw_only: true
    description: "Active RCG Hub bridge owning git_axis, meta_ledger, and circuit."
  - name: run_id
    type: str
    kw_only: true
    description: "Unique run identifier combining root_name and specification digest."
  - name: projected_ledger
    type: Dict[str, Any]
    kw_only: true
    description: "M2 hidden ETA budget dict (eta_build, eta_debug, buffer)."
  - name: actual_nodes_built
    type: int
    kw_only: true
    description: "Count of nodes constructed during the run."
  - name: actual_repair_rounds
    type: int
    kw_only: true
    description: "Total M4 repair rounds consumed across all nodes."
  - name: copy_inertia_strikes
    type: int
    default: "0"
    kw_only: true
    description: "Repeated identical-SHA rewrite count attributed to M3B."
  - name: false_pass_reworks
    type: int
    default: "0"
    kw_only: true
    description: "Count of prior passing nodes invalidated by downstream verification."
  - name: repeated_node_failures
    type: int
    default: "0"
    kw_only: true
    description: "Count of nodes failing across >1 repair rounds."
  - name: wall_time_s
    type: float
    default: "0.0"
    kw_only: true
    description: "Total run wall-clock duration in seconds."
  - name: pass_rate
    type: float
    default: "1.0"
    kw_only: true
    description: "Fraction of verified nodes in [0.0, 1.0]."
  - name: repair_efficiency
    type: float
    default: "1.0"
    kw_only: true
    description: "Normalized repair efficiency score 1 / (1 + repairs_per_node)."
  - name: active_clones_or_variants
    type: Optional[Dict[str, str]]
    default: "None"
    kw_only: true
    description: "Optional clone/specialist variant tags registered under @rcg/self/mind/variant/*."
outputs:
  name: telemetry_record
  type: Dict[str, Any]
  description: "Recorded upgrade verdict, changed components, deltas, and eta_eval attribution."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "register_node / add_edge"
    description: "Stores @rcg/self/mind/* self-referential Mind organ nodes and sub_node_of edges."
```

Phase B target: `Research/pyramid_graph_model/mind/m5_final_delivery.py` (`M5FinalDeliveryModule.record_mindseye_telemetry`; compat `TwoRCGBridge.record_mindseye_run_telemetry` + `rcg_git_mindseye_telemetry.py`).
