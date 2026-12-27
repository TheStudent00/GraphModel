---
id: graph_model.certainty_rungs_and_solver
level: 1
status: draft
settled_by: project-lead
supersedes: null
designation: code (package)
node:
    name: certainty_rungs_and_solver
    path: Planning/node_0_1_certainty_rungs_and_solver/CORE_0_1_certainty_rungs_and_solver.md
super_node:
    name: graph_model
    path: ../CORE_0.md
sub_nodes:
    - name: stratified_maxsat_belief_revision
      path: node_0_1_0_stratified_maxsat_belief_revision/CORE_0_1_0_stratified_maxsat_belief_revision.md
    - name: seam_splitting_and_witness_loop
      path: node_0_1_1_seam_splitting_and_witness_loop/CORE_0_1_1_seam_splitting_and_witness_loop.md
    - name: oss_260_single_section_evaluation
      path: node_0_1_2_oss_260_single_section_evaluation/CORE_0_1_2_oss_260_single_section_evaluation.md
---

# CORE 0_1 — certainty_rungs_and_solver

## metadata

- **id:** graph_model.certainty_rungs_and_solver
- **level:** 1
- **status:** draft
- **designation:** code (package)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [graph_model](../CORE_0.md)

## sub_nodes

- [stratified_maxsat_belief_revision](node_0_1_0_stratified_maxsat_belief_revision/CORE_0_1_0_stratified_maxsat_belief_revision.md) — Implements hierarchical computational belief revision over `mechanical_frame_solver.py` `unsat_core` certificates by sampling continuous stiffness weights from the monotonic stepping sine-wave continuum so verified `Rung 0` observations are never discarded and foundational `Rung 1` beliefs are questioned only when lower-certainty repairs fail.
- [seam_splitting_and_witness_loop](node_0_1_1_seam_splitting_and_witness_loop/CORE_0_1_1_seam_splitting_and_witness_loop.md) — Replaces `m3c_synthesis_probing.py`'s freeform LLM multiple-choice guessing in `graph_model_v2_lossless.py` with complexity-bounded seam splitting, `M4` calculator-verified step traces, and active `distinguishing_witness` version-space bisection.
- [oss_260_single_section_evaluation](node_0_1_2_oss_260_single_section_evaluation/CORE_0_1_2_oss_260_single_section_evaluation.md) — Empirical benchmark and trajectory-generation harness (`run_oss_260_single_section_sweep.py` + `oss_single_section_todo_dataset.json`) anchoring all `RCG` learning and solver claims on `3,886+` mutation-verified open-source input-output observations.

## definition

Formalizes and wires the computational logic bridge between `RCG`'s smooth differentiable certainty continuum (with `Rung 0`..`Rung 3` as human shorthand for priority bands) and deterministic deductive/SMT synthesis (`mechanical_frame_solver.py` + `M4` Laboratory on Cloud Tower).

## certainty_continuum_bridge

1. **Monotonic Stepping Sine-Wave Parameterization:** Certainty stiffness is parameterized continuously via $f(u) = u - \frac{\alpha}{2\pi N}\sin(2\pi N u)$ ($0 \le \alpha < 1$, $f'(u) = 1 - \alpha\cos(2\pi N u) \ge 1 - \alpha > 0$), creating $N$ soft plateau terraces with gentle restoring curvature separated by smooth differentiable ramps.
2. **Solver Coupling:** `Rung 0`..`Rung 3` label the priority bands on human dashboards and `unsat_core` reports, while the `MaxSAT` / deductive solver samples continuous stiffness weights directly from $f(u)$ so neural plasticity and symbolic belief revision share one continuous geometry.
