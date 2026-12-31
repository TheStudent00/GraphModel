---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: belief_revision
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_4_belief_revision/CORE_0_5_0_4_belief_revision.md
super_node:
    name: reflective_call_graph
    path: ../CORE_0_5_0_reflective_call_graph.md
sub_nodes:
    - name: BeliefAtom
      path: node_0_5_0_4_0_BeliefAtom/CORE_0_5_0_4_0_BeliefAtom.md
    - name: MaxSATRevisionResult
      path: node_0_5_0_4_1_MaxSATRevisionResult/CORE_0_5_0_4_1_MaxSATRevisionResult.md
    - name: continuous_stiffness_weight
      path: node_0_5_0_4_2_continuous_stiffness_weight/CORE_0_5_0_4_2_continuous_stiffness_weight.md
    - name: revise_stratified_beliefs
      path: node_0_5_0_4_3_revise_stratified_beliefs/CORE_0_5_0_4_3_revise_stratified_beliefs.md
    - name: archive_falsified_node
      path: node_0_5_0_4_4_archive_falsified_node/CORE_0_5_0_4_4_archive_falsified_node.md
    - name: record_m3b_vs_m3c_conflict
      path: node_0_5_0_4_5_record_m3b_vs_m3c_conflict/CORE_0_5_0_4_5_record_m3b_vs_m3c_conflict.md
---

# CORE 0_5_0_4 — belief_revision

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reflective_call_graph](../CORE_0_5_0_reflective_call_graph.md)

## sub_nodes

- [BeliefAtom](node_0_5_0_4_0_BeliefAtom/CORE_0_5_0_4_0_BeliefAtom.md) — code (class) — Z3-backed belief constraint dataclass with [0.0, 1.0] certainty clamping, is_hard sacred/0.95 predicate, and rung_band property.
- [MaxSATRevisionResult](node_0_5_0_4_1_MaxSATRevisionResult/CORE_0_5_0_4_1_MaxSATRevisionResult.md) — code (class) — Structured outcome dataclass carrying hard_consistent, surviving/retracted belief & node IDs, stiffness_weights, unsat_cores, and to_dict().
- [continuous_stiffness_weight](node_0_5_0_4_2_continuous_stiffness_weight/CORE_0_5_0_4_2_continuous_stiffness_weight.md) — code (function) — Maps smooth stepping certainty f(u) to strictly monotonic positive integer MaxSAT stiffness weight max(1, int(round(100.0 * (base_scale ** (4.0 * f_u))))).
- [revise_stratified_beliefs](node_0_5_0_4_3_revise_stratified_beliefs/CORE_0_5_0_4_3_revise_stratified_beliefs.md) — code (function) — Zero-LLM Z3 StratifiedMaxSAT engine hard-pinning Rung 0 witnesses (DIRECT=1.00), isolating advisory M3A diagnoses (DIRECT=0.30), and peeling Rung 3 -> Rung 2 -> Rung 1.
- [archive_falsified_node](node_0_5_0_4_4_archive_falsified_node/CORE_0_5_0_4_4_archive_falsified_node.md) — code (function) — Archives falsified draft nodes to RCG 1 falsified_rcg_nodes.jsonl.gz, binds falsified_by RCGConnector in ActiveRCGCircuit, sets WarmHeader.falsified = True, and clamps positive attention_gain_v1 weights.
- [record_m3b_vs_m3c_conflict](node_0_5_0_4_5_record_m3b_vs_m3c_conflict/CORE_0_5_0_4_5_record_m3b_vs_m3c_conflict.md) — code (function) — Writes first-class CONFLICT_FLAGGED_M3B_VS_M3C node and m3b_vs_m3c_conflict RCGConnector edge into ActiveRCGCircuit without silent test deletion.

## definition

Zero-LLM `StratifiedMaxSAT` belief revision, falsified-node archiving, and conflict preservation engine for the `Reflective Call Graph` (`Research/pyramid_graph_model/rcg/belief_revision.py`; compat `stratified_maxsat.py`, `per_node_lab_verifier.py`, `rcg_epistemic_engine.py`). Keeps sacred `Rung 0` empirical observations (`DIRECT=1.00`) strictly isolated from advisory `M3A` structural diagnoses (`DIRECT=0.30`), retracts contradicted assumptions from `Rung 3` upward, archives falsified nodes into `RCG 1` (`falsified_rcg_nodes.jsonl.gz`), and preserves `CONFLICT_FLAGGED_M3B_VS_M3C` disputes as first-class RCG edges.

## rcg_reads_and_writes

- **Reads:** `BeliefAtom` constraints grounded in `M4` Laboratory verdicts (`[0_5_3_2]`), smooth certainty weights (`[0_5_0_3]`), `ActiveRCGCircuit` (`[0_5_0_2]`), `TwoTierLatentVault` (`WarmHeader`, `DeepStackEntry`), and `M3B`-vs-`M3C` `BehavioralVerificationResult` mismatches.
- **Writes:** Mutates retracted `WarmHeader` nodes (`status="falsified"`, `+0.50` `mismatch_tension`, CoW differentiation) via `ActiveRCGCircuit.apply_maxsat_revision`; appends compressed records to `RCG 1` `falsified_rcg_nodes.jsonl.gz` with `falsified_by` connectors and `log_gain <= 0.0` clamping; registers `CONFLICT_FLAGGED_M3B_VS_M3C` nodes and `m3b_vs_m3c_conflict` connectors.

## algorithm_and_branching

1. Represent each belief constraint as a `BeliefAtom` (`[0_5_0_4_0]`) and map its smooth stepping certainty $f(u)$ to a strictly monotonic positive integer stiffness weight via `continuous_stiffness_weight` (`[0_5_0_4_2]`).
2. Run `revise_stratified_beliefs` (`[0_5_0_4_3]`): hard-pin sacred `Rung 0` witnesses (`DIRECT=1.00`), keep advisory `M3A` (`DIRECT=0.30`) soft, solve weighted MaxSAT via Z3 `Optimize`, extract minimal `unsat_core` explanations, peel `Rung 3 -> Rung 2 -> Rung 1`, and emit `MaxSATRevisionResult` (`[0_5_0_4_1]`).
3. Archive any retracted/falsified draft node via `archive_falsified_node` (`[0_5_0_4_4]`) into `falsified_rcg_nodes.jsonl.gz` and clamp `attention_gain_v1 <= 0.0`.
4. Whenever `M3B` code and `M3C` tests disagree without an authoritative `Rung 0` / `M1` worked example, invoke `record_m3b_vs_m3c_conflict` (`[0_5_0_4_5]`) instead of silently deleting tests.

## edge_cases_and_invariants

- **Sacred `Rung 0` Inviolability:** Neither `revise_stratified_beliefs` nor `archive_falsified_node` may retract or falsify a sacred `Rung 0` observation; contradictory `Rung 0` axioms return `hard_consistent=False` with an explicit `hard_unsat_core`.
- **Zero Positive-Gain Leak:** Falsified nodes are excluded from `build_certainty_gated_kv_plan` and clamped `log_gain <= 0.0`.
- **No Silent Test Deletion:** `record_m3b_vs_m3c_conflict` preserves failing `M3C` test excerpts verbatim in `CONFLICT_FLAGGED_M3B_VS_M3C` records.

## design

```yaml
sub_nodes:
  - BeliefAtom
  - MaxSATRevisionResult
  - continuous_stiffness_weight
  - revise_stratified_beliefs
  - archive_falsified_node
  - record_m3b_vs_m3c_conflict
co_nodes:
  - node
  - connector
  - active_circuit
  - certainty
```

Phase B target: `Research/pyramid_graph_model/rcg/belief_revision.py` (compat: `Research/proto_graph_model/stratified_maxsat.py`, `per_node_lab_verifier.py`, `rcg_epistemic_engine.py`).
