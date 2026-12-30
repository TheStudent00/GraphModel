---
id: graph_model.certainty_rungs_and_solver.oss_260_single_section_evaluation
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: oss_260_single_section_evaluation
    path: Planning/node_0_1_certainty_rungs_and_solver/node_0_1_2_oss_260_single_section_evaluation/CORE_0_1_2_oss_260_single_section_evaluation.md
super_node:
    name: certainty_rungs_and_solver
    path: ../CORE_0_1_certainty_rungs_and_solver.md
sub_nodes:
    - name: harvest_belief_revision_trajectories
      designation: code (function)
      in_file: true
    - name: score_jagged_capability_matrix
      designation: code (function)
      in_file: true
---

# CORE 0_1_2 — oss_260_single_section_evaluation

## metadata

- **id:** graph_model.certainty_rungs_and_solver.oss_260_single_section_evaluation
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [certainty_rungs_and_solver](../CORE_0_1_certainty_rungs_and_solver.md)

## sub_nodes

- harvest_belief_revision_trajectories — code (function) *(has_core: false)*
- score_jagged_capability_matrix — code (function) *(has_core: false)*

## definition

Empirical benchmark and trajectory-generation harness (`run_oss_260_single_section_sweep.py` + `oss_single_section_todo_dataset.json`) anchoring all `RCG` learning and solver claims on `3,886+` mutation-verified open-source input-output observations.
