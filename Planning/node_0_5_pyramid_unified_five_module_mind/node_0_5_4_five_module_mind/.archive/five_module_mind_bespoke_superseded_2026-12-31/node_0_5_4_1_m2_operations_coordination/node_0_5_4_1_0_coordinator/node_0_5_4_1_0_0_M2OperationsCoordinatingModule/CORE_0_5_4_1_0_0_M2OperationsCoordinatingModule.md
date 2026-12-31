---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: M2OperationsCoordinatingModule
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_0_coordinator/node_0_5_4_1_0_0_M2OperationsCoordinatingModule/CORE_0_5_4_1_0_0_M2OperationsCoordinatingModule.md
super_node:
    name: coordinator
    path: ../CORE_0_5_4_1_0_coordinator.md
sub_nodes:
    - name: schedule_bottom_up_waves
      path: node_0_5_4_1_0_0_0_schedule_bottom_up_waves/CORE_0_5_4_1_0_0_0_schedule_bottom_up_waves.md
    - name: update_ops_rcg_state
      path: node_0_5_4_1_0_0_1_update_ops_rcg_state/CORE_0_5_4_1_0_0_1_update_ops_rcg_state.md
    - name: check_and_escalate_if_overrun
      path: node_0_5_4_1_0_0_2_check_and_escalate_if_overrun/CORE_0_5_4_1_0_0_2_check_and_escalate_if_overrun.md
---

# CORE 0_5_4_1_0_0 — M2OperationsCoordinatingModule

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.coordinator.M2OperationsCoordinatingModule
- **level:** 5
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [coordinator](../CORE_0_5_4_1_0_coordinator.md)

## sub_nodes

- [schedule_bottom_up_waves](node_0_5_4_1_0_0_0_schedule_bottom_up_waves/CORE_0_5_4_1_0_0_0_schedule_bottom_up_waves.md) — Topological bottom-up wave scheduler on `M2OperationsCoordinatingModule` (`Research/pyramid_graph_model/mind/m2/coordinator.py`; grounded in `compute_bottom_up_waves` at `m3a_two_pass_ontology_pyramid.py:1331` and `select_repair_target_respecting_shield` at `per_node_lab_verifier.py`).
- [update_ops_rcg_state](node_0_5_4_1_0_0_1_update_ops_rcg_state/CORE_0_5_4_1_0_0_1_update_ops_rcg_state.md) — Write-Before-Send operational-state committer (`update_hidden_eta` + `record_cycle_telemetry` in `lossless_trinity_pyramid.py:1768-1811` + Phase B `update_ops_rcg_state`).
- [check_and_escalate_if_overrun](node_0_5_4_1_0_0_2_check_and_escalate_if_overrun/CORE_0_5_4_1_0_0_2_check_and_escalate_if_overrun.md) — Budget-overrun detector and solved-vs-open escalation dispatcher (`check_and_escalate_if_overrun` in `lossless_trinity_pyramid.py:1979-2018` upgraded to Phase B reference-only messaging).

## definition

Stateful `M2` coordinator class (`Research/pyramid_graph_model/lossless_trinity_pyramid.py:1717`) owning `ChronologyInertGate(name="m2_eta_chronology", min_runs=8)`, the hidden `_hidden_budget_ledger` (`eta_build`, `eta_debug`, `buffer`, `gate_g`, `turns_elapsed`, `overrun_escalated`), and the three `local_depth=0` `LosslessMultiBasisPyramid` liaison pyramids (`implementation_liaison`, `laboratory_liaison`, `delivery_liaison`; compat aliases `coder_liaison`, `lab_liaison`, `output_liaison`). Coordinates bottom-up execution waves, `@rcg/ops/*` state persistence, and budget-overrun escalation.

## class_invariants_and_liaison_topology

1. **Strict `local_depth=0` Liaison Guard:** `__init__` raises `ValueError` whenever `liaison_local_depth < 0` or `liaison_local_depth > (1 if allow_single_local_layer else 0)` so liaisons perform strictly single-step `Global-Up` / `Global-Down` projections.
2. **Inert Chronology Gate (`g=0.0`):** `self.chronology_gate` holds `gate == 0.0` for the first `min_chronology_runs` (`8`) verified cycles with positive SNR delta (`min_snr=0.25`), returning exact `base_build` and `base_debug` until chronology maturity unlocks `learned_delta`.
3. **ETA Firewall Isolation:** Hidden `ETA` fields remain strictly inside `_hidden_budget_ledger` and `@rcg/ops/budget` (readable by `M2`, `M5`, and `MindsEye`), never appearing inside `implementation_liaison` or `M3` envelopes.

## design

```yaml
bases: []
inputs:
  - name: liaison_local_depth
    type: int
    default: "0"
    description: "Pyramid local depth enforced <= 0 unless allow_single_local_layer is True."
  - name: allow_single_local_layer
    type: bool
    default: "False"
    description: "Permits at most local_depth=1 only when explicitly enabled for ablation studies."
  - name: min_chronology_runs
    type: int
    default: "8"
    description: "Minimum verified runs required before ChronologyInertGate gate g rises above 0.0."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison
    name: implementation_liaison
    contract: "Woken via reference-only RCGReferenceEnvelope for M3A/M3B/M3C architecture, build, repair, and test authoring."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.laboratory_liaison
    name: laboratory_liaison
    contract: "Woken via reference-only RCGReferenceEnvelope for zero-LLM M4 verification."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.delivery_liaison
    name: delivery_liaison
    contract: "Woken via reference-only RCGReferenceEnvelope for zero-LLM M5 final or escalated delivery."
sub_nodes:
  - schedule_bottom_up_waves
  - update_ops_rcg_state
  - check_and_escalate_if_overrun
```

Phase B target: `Research/pyramid_graph_model/mind/m2/coordinator.py` (`M2OperationsCoordinatingModule`).
