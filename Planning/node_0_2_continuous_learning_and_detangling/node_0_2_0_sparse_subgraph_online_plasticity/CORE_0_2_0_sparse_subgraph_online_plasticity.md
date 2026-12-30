---
id: graph_model.continuous_learning_and_detangling.sparse_subgraph_online_plasticity
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: sparse_subgraph_online_plasticity
    path: Planning/node_0_2_continuous_learning_and_detangling/node_0_2_0_sparse_subgraph_online_plasticity/CORE_0_2_0_sparse_subgraph_online_plasticity.md
super_node:
    name: continuous_learning_and_detangling
    path: ../CORE_0_2_continuous_learning_and_detangling.md
sub_nodes:
    - name: compute_surprise_gated_step
      designation: code (function)
      in_file: true
    - name: break_rigid_attractor_fast_delta
      designation: code (function)
      in_file: true
---

# CORE 0_2_0 — sparse_subgraph_online_plasticity

## metadata

- **id:** graph_model.continuous_learning_and_detangling.sparse_subgraph_online_plasticity
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [continuous_learning_and_detangling](../CORE_0_2_continuous_learning_and_detangling.md)

## sub_nodes

- compute_surprise_gated_step — code (function) *(has_core: false)*
- break_rigid_attractor_fast_delta — code (function) *(has_core: false)*

## definition

Localized continuous-learning optimizer ensuring that online updates touch only the `0.1%–2%` of `RCG` nodes and connectors active on the current task, scaling plasticity inversely with verified certainty inertia.
