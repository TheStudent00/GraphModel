---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.update_ops_rcg_state
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: update_ops_rcg_state
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_0_coordinator/node_0_5_4_1_0_0_M2OperationsCoordinatingModule/node_0_5_4_1_0_0_1_update_ops_rcg_state/CORE_0_5_4_1_0_0_1_update_ops_rcg_state.md
super_node:
    name: M2OperationsCoordinatingModule
    path: ../CORE_0_5_4_1_0_0_M2OperationsCoordinatingModule.md
sub_nodes: []
---

# CORE 0_5_4_1_0_0_1 — update_ops_rcg_state

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.update_ops_rcg_state
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M2OperationsCoordinatingModule](../CORE_0_5_4_1_0_0_M2OperationsCoordinatingModule.md)

## sub_nodes

*(none — leaf node)*

## definition

Write-Before-Send operational-state committer (`update_hidden_eta` + `record_cycle_telemetry` in `lossless_trinity_pyramid.py:1768-1811` + Phase B `update_ops_rcg_state`). Advances `ChronologyInertGate(min_runs=8)`, computes `(eta_build, eta_debug, buffer)` hidden budgets (`0.15 * (eta_build + eta_debug)`), and persists wave queues, triage certainty flags, and open `CONFLICT_FLAGGED_M3B_VS_M3C` pointers into `@rcg/ops/*` Hub nodes before any liaison dispatch occurs.

## signature_and_data_shapes

```python
def update_ops_rcg_state(
    self,
    bridge: TwoRCGBridge,
    *,
    base_build: float = 4.0,
    base_debug: float = 2.0,
    learned_delta: float = 1.5,
    turns_elapsed: int = 0,
    snr_delta: Optional[float] = None,
    wave_plan: Optional[Dict[str, Any]] = None,
    open_conflicts: Sequence[str] = (),
    backend: Any = None,
) -> Dict[str, str]:
    ...
```

- **Return Structure:** Mapping of canonical `@rcg/ops/*` control URIs written in this commit: `{"budget_ref": "@rcg/ops/budget", "wave_queue_ref": "@rcg/ops/wave_queue", "conflict_queue_ref": "@rcg/ops/conflicts", "chronology_ref": "@rcg/ops/chronology"}`.

## rcg_reads_and_writes

- **Reads:** `self.chronology_gate.gate`, `self.chronology_gate.recorded_runs`, `self._last_base_build`, `self._last_base_debug`, and incoming `wave_plan` / `open_conflicts`.
- **Writes (Write-Before-Send into Hub `[0_5_0]`):**
  - Registers/updates `@rcg/ops/budget` (hidden `eta_build`, `eta_debug`, `buffer`, `total_budget`, `turns_elapsed`, `overrun_flag`, `overrun_escalated`) in `bridge.vault` and `bridge.circuit` — **strictly tagged `eta_restricted=True` and never referenced by `implementation_liaison` / `M3` envelopes**.
  - Registers/updates `@rcg/ops/wave_queue` (ordered wave lists, `blame_priority_refs`, `shielded_refs`, non-ETA routing tokens) safe for liaison `control_ref` attachment.
  - Registers/updates `@rcg/ops/conflicts` holding unresolved `CONFLICT_FLAGGED_M3B_VS_M3C` URIs and binds `guards_reachability_of` edges from `@rcg/ops/conflicts` to each disputed node.
  - Registers/updates `@rcg/ops/chronology` holding `recorded_runs`, `min_runs=8`, `cumulative_snr`, and `gate_g`.

## algorithm_and_branching

1. **Optional Chronology Observation:** If `snr_delta is not None`, call `self.chronology_gate.observe_run(snr_delta)`, which increments `recorded_runs`, updates `cumulative_snr = 0.8 * cumulative_snr + 0.2 * snr_delta`, and keeps `gate == 0.0` until `recorded_runs >= 8` and `cumulative_snr >= 0.25`.
2. **Hidden Budget Calculation (`update_hidden_eta`):** Store `_last_base_build = float(base_build)` and `_last_base_debug = float(base_debug)`. Evaluate `eta_build = chronology_gate.apply(base_build, learned_delta)` and `eta_debug = chronology_gate.apply(base_debug, learned_delta * 0.5)`; set `buffer = round(0.15 * (eta_build + eta_debug), 4)` and compute `total_budget = eta_build + eta_debug + buffer` plus `overrun = int(turns_elapsed) > total_budget`.
3. **Update In-Memory Ledger & Commit `@rcg/ops/*` Nodes:** Refresh `self._hidden_budget_ledger` and register `@rcg/ops/budget`, `@rcg/ops/chronology`, `@rcg/ops/wave_queue`, and `@rcg/ops/conflicts` in `bridge.vault` / `bridge.circuit` (encoding live `RCG 2` handles for non-restricted ops nodes when `backend` is supplied).
4. **Enforce `M3` ETA Firewall Separation:** Keep `@rcg/ops/budget` and `@rcg/ops/chronology` disjoint from `@rcg/ops/wave_queue` and strip any ETA keys (`strip_eta_from_payload`) before persisting `@rcg/ops/wave_queue` so even indirect `dereference_envelope_bundle` reads by `M3` never observe budget values.
5. **Persist Connector Edges:** Bind `sub_node_of` edges from each `@rcg/ops/*` leaf to `@rcg/ops/root` and return the four URI handles.

## edge_cases_and_invariants

- **Inert Gate Guarantee:** While `recorded_runs < 8`, `gate_g == 0.0` strictly, guaranteeing `eta_build == base_build` and `eta_debug == base_debug` regardless of `learned_delta`.
- **Zero `ETA` Leakage:** `M3` envelopes may set `control_ref="@rcg/ops/wave_queue"` (or `None`), NEVER `@rcg/ops/budget` or `@rcg/ops/chronology`; `assert_reference_only_envelope` raises `ETA_FIREWALL_VIOLATION` on any violation.
- **Deterministic Rounding:** All float ledger fields round cleanly to 4 decimal places (`gate_g` to 6 decimal places) for reproducible snapshots.

## design

```yaml
inputs:
  - name: self
    type: M2OperationsCoordinatingModule
    description: "Coordinator instance owning chronology_gate and _hidden_budget_ledger."
  - name: bridge
    type: TwoRCGBridge
    description: "Central Active RCG bridge where @rcg/ops/* nodes and connectors are committed."
  - name: base_build
    type: float
    default: "4.0"
    kw_only: true
    description: "Baseline build-phase turn budget prior to chronology gate adaptation."
  - name: base_debug
    type: float
    default: "2.0"
    kw_only: true
    description: "Baseline debug-phase turn budget prior to chronology gate adaptation."
  - name: learned_delta
    type: float
    default: "1.5"
    kw_only: true
    description: "Learned adaptation delta gated by chronology_gate.gate (0.0 until verified)."
  - name: turns_elapsed
    type: int
    default: "0"
    kw_only: true
    description: "Current turn counter evaluated against eta_build + eta_debug + buffer."
  - name: snr_delta
    type: Optional[float]
    default: "None"
    kw_only: true
    description: "Optional run SNR delta advancing chronology_gate.observe_run when supplied."
  - name: wave_plan
    type: Optional[Dict[str, Any]]
    default: "None"
    kw_only: true
    description: "Output from schedule_bottom_up_waves persisted into @rcg/ops/wave_queue."
  - name: open_conflicts
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Unresolved CONFLICT_FLAGGED_M3B_VS_M3C node URIs written into @rcg/ops/conflicts."
  - name: backend
    type: Optional[Any]
    default: "None"
    kw_only: true
    description: "Optional latent backend used to encode non-restricted @rcg/ops/* RCG 2 handles."
outputs:
  name: ops_refs
  type: Dict[str, str]
  description: "Dictionary of committed @rcg/ops/* node URIs (budget_ref, wave_queue_ref, conflict_queue_ref, chronology_ref)."
raises: []
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule.check_and_escalate_if_overrun
    name: check_and_escalate_if_overrun
    contract: "Reads committed @rcg/ops/budget state to decide whether to wake delivery_liaison."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Blocks any M3 envelope attempting to pass @rcg/ops/budget or @rcg/ops/chronology."
```

Phase B target: `Research/pyramid_graph_model/mind/m2/coordinator.py` (`M2OperationsCoordinatingModule.update_ops_rcg_state`; compat `update_hidden_eta` / `record_cycle_telemetry`).
