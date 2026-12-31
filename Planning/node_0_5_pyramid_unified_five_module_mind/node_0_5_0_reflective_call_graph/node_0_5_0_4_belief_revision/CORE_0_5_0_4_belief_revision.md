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
    - name: revise_stratified_beliefs
      designation: code (method)
      has_core: false
    - name: archive_falsified_node
      designation: code (method)
      has_core: false
    - name: record_m3b_vs_m3c_conflict
      designation: code (method)
      has_core: false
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

- revise_stratified_beliefs — code (method) *(has_core: false)*
- archive_falsified_node — code (method) *(has_core: false)*
- record_m3b_vs_m3c_conflict — code (method) *(has_core: false)*

## definition

Zero-LLM `StratifiedMaxSAT` belief revision, falsified-node archiving, and conflict preservation engine for the `Reflective Call Graph` (`Research/pyramid_graph_model/rcg/belief_revision.py`; compat `per_node_lab_verifier.py` / `rcg_epistemic_engine.py`). Keeps sacred `Rung 0` empirical observations (`DIRECT=1.00`) strictly isolated from advisory `M3A` structural diagnoses (`DIRECT=0.30`), retracts contradicted assumptions from `Rung 3` upward, archives falsified nodes into `RCG 1`, and preserves `CONFLICT_FLAGGED_M3B_VS_M3C` disputes as first-class RCG edges.

## epistemic_revision_invariants

1. **Sacred `Rung 0` & Stratified Peeling (`revise_stratified_beliefs`):**
   - Empirical `(input -> output / exception)` witnesses stamped by `M4` Laboratory (`[0_5_3_2]`) remain sacred `Rung 0` truth (`DIRECT=1.00`), strictly separated from advisory `M3A` diagnoses (`DIRECT=0.30`).
   - Contradictions peel `Rung 3` working guesses first, relax `Rung 2` over-trimmed structural boxes second, and escalate `Rung 1` specification readings only when `Rung 0 + Rung 1` alone are unsatisfiable (aligned with `[0_1_0]`).
2. **Falsification Archiving (`archive_falsified_node`):**
   - Moves contradicted draft nodes into `RCG 1`'s compressed `falsified_rcg_nodes.jsonl.gz`, records `falsified_by` connectors in `ActiveRCGCircuit`, and zeros positive attention gains so falsified priors never contaminate subsequent synthesis.
3. **Typed Conflict Preservation (`record_m3b_vs_m3c_conflict`):**
   - Whenever `M3B` implementation and `M3C` test expectations disagree without an authoritative `M1` worked example or `Rung 0` witness, writes an explicit `CONFLICT_FLAGGED_M3B_VS_M3C` node and `m3b_vs_m3c_conflict` `RCGConnector` edge instead of silently dropping failing tests.

## co_node_boundaries

- **Upstream Premises:** Empirical verdicts and witnesses from `laboratory` (`[0_5_3]`); `M3B`-vs-`M3C` disputes from `m3c_test_authoring` (`[0_5_4_2_2]`).
- **Co-Nodes:** Updates `WarmHeader` flags in `node` (`[0_5_0_0]`), writes typed edges in `connector` (`[0_5_0_1]`) and `active_circuit` (`[0_5_0_2]`), and informs `certainty` (`[0_5_0_3]`).
- **Downstream Dependents:** Exposes retracted assumptions, archived falsifications, and conflict nodes to `M2`, `M3A`, `M3B`, `M4`, and `M5`.

## design

```yaml
inline:
  revise_stratified_beliefs:
    designation: code (method)
    description: "Runs zero-LLM StratifiedMaxSAT belief revision across ActiveRCGCircuit, keeping Rung 0 sacred while peeling lower-rung assumptions."
  archive_falsified_node:
    designation: code (method)
    description: "Archives falsified RCG nodes into falsified_rcg_nodes.jsonl.gz, attaches a falsified_by connector, and zeros positive attention gains."
  record_m3b_vs_m3c_conflict:
    designation: code (method)
    description: "Writes explicit CONFLICT_FLAGGED_M3B_VS_M3C conflict nodes and m3b_vs_m3c_conflict connector edges into ActiveRCGCircuit without silent test deletion."
```

Phase B target: `Research/pyramid_graph_model/rcg/belief_revision.py` (compat: `per_node_lab_verifier.py` / `rcg_epistemic_engine.py`).
