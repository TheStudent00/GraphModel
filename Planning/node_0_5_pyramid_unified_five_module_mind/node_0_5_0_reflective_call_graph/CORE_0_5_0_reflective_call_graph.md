---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
node:
    name: reflective_call_graph
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/CORE_0_5_0_reflective_call_graph.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: node
      path: node_0_5_0_0_node/CORE_0_5_0_0_node.md
    - name: connector
      path: node_0_5_0_1_connector/CORE_0_5_0_1_connector.md
    - name: active_circuit
      path: node_0_5_0_2_active_circuit/CORE_0_5_0_2_active_circuit.md
    - name: certainty
      path: node_0_5_0_3_certainty/CORE_0_5_0_3_certainty.md
    - name: belief_revision
      path: node_0_5_0_4_belief_revision/CORE_0_5_0_4_belief_revision.md
---

# CORE 0_5_0 — reflective_call_graph

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph
- **level:** 2
- **status:** draft
- **designation:** grouping
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- [node](node_0_5_0_0_node/CORE_0_5_0_0_node.md) — Central `PlanPlanNodeSpec`, `TwoRCGBridge`, `O(1)` reference dereferencer, and universal `<1 ms` front-door context scanner module (`Research/pyramid_graph_model/rcg/node.py`; compat `Research/pyramid_graph_model/two_rcg_bridge.py`).
- [connector](node_0_5_0_1_connector/CORE_0_5_0_1_connector.md) — Shared typed `Reflective Call Graph` (`RCG`) connector archetypes, ultra-compact `__slots__` endpoint bindings, and pluggable learned operator hooks (`Research/pyramid_graph_model/rcg/connector.py`; compat `Research/pyramid_graph_model/rcg_connectors.py`).
- [active_circuit](node_0_5_0_2_active_circuit/CORE_0_5_0_2_active_circuit.md) — Active multi-hop `Reflective Call Graph` (`RCG`) message-passing engine (`Research/pyramid_graph_model/rcg/active_circuit.py`; compat `Research/proto_graph_model/active_rcg_circuit.py`, `Research/pyramid_graph_model/rcg_connectors.py`, and `Research/pyramid_graph_model/two_rcg_bridge.py`).
- [certainty](node_0_5_0_3_certainty/CORE_0_5_0_3_certainty.md) — Deterministic zero-LLM 7-axis mechanical input-certainty engine (`Research/pyramid_graph_model/rcg/certainty.py`; compat `rcg_input_certainty.py`).
- [belief_revision](node_0_5_0_4_belief_revision/CORE_0_5_0_4_belief_revision.md) — Zero-LLM `StratifiedMaxSAT` belief revision, falsified-node archiving, and conflict preservation engine for the `Reflective Call Graph` (`Research/pyramid_graph_model/rcg/belief_revision.py`; compat `stratified_maxsat.py`, `per_node_lab_verifier.py`, `rcg_epistemic_engine.py`).

## definition

The **Central Active `RCG` (`Reflective Call Graph`) Hub** around which all five modules (`M1`..`M5`) orbit. Originating from `ModelModel` and `PseudoCoup` (evolving from syntax tree -> static call graph -> a self-inspecting, self-modifying Reflective Call Graph), this pillar unifies `RCG 1` permanent git-backed `PlanPlan` memory, live 48-layer KV `RCG 2` handles (`[0_5_0_0]`), shared typed `RCGConnector` archetypes (`[0_5_0_1]`), multi-hop `ActiveRCGCircuit` propagation (`[0_5_0_2]`), 7-axis mechanical certainty (`[0_5_0_3]`), and `StratifiedMaxSAT` belief revision (`[0_5_0_4]`).

## design

```yaml
sub_nodes:
  - node
  - connector
  - active_circuit
  - certainty
  - belief_revision
```
