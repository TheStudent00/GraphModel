---
id: graph_model.certainty_rungs_and_solver.stratified_maxsat_belief_revision
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: stratified_maxsat_belief_revision
    path: Planning/node_0_1_certainty_rungs_and_solver/node_0_1_0_stratified_maxsat_belief_revision/CORE_0_1_0_stratified_maxsat_belief_revision.md
super_node:
    name: certainty_rungs_and_solver
    path: ../CORE_0_1_certainty_rungs_and_solver.md
sub_nodes:
    - name: solve_with_stratified_assumptions
      designation: code (function)
      in_file: true
    - name: relax_rung2_structural_box
      designation: code (function)
      in_file: true
    - name: escalate_rung1_premise_reevaluation
      designation: code (function)
      in_file: true
---

# CORE 0_1_0 — stratified_maxsat_belief_revision

## metadata

- **id:** graph_model.certainty_rungs_and_solver.stratified_maxsat_belief_revision
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [certainty_rungs_and_solver](../CORE_0_1_certainty_rungs_and_solver.md)

## sub_nodes

- solve_with_stratified_assumptions — code (function) *(has_core: false)*
- relax_rung2_structural_box — code (function) *(has_core: false)*
- escalate_rung1_premise_reevaluation — code (function) *(has_core: false)*

## definition

Implements hierarchical computational belief revision over `mechanical_frame_solver.py` `unsat_core` certificates by sampling continuous stiffness weights from the monotonic stepping sine-wave continuum so verified `Rung 0` observations are never discarded and foundational `Rung 1` beliefs are questioned only when lower-certainty repairs fail.

## continuous_stiffness_sampling

1. **Priority Band Shorthand on a Smooth Continuum:** `Rung 0`..`Rung 3` act strictly as human shorthand for the $N$ soft plateau terraces of $f(u) = u - \frac{\alpha}{2\pi N}\sin(2\pi N u)$ ($0 \le \alpha < 1$, $f'(u) = 1 - \alpha\cos(2\pi N u) \ge 1 - \alpha > 0$).
2. **Continuous MaxSAT Weighting:** `solve_with_stratified_assumptions` hard-pins verified `Rung 0` observations and samples continuous penalty/stiffness weights along $f(u)$ for soft assumptions, while `relax_rung2_structural_box` and `escalate_rung1_premise_reevaluation` traverse the smooth differentiable ramps between plateau terraces without discontinuous threshold artifacts.
