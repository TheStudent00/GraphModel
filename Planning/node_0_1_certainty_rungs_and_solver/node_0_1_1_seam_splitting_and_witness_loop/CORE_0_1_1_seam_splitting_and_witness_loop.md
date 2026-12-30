---
id: graph_model.certainty_rungs_and_solver.seam_splitting_and_witness_loop
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: seam_splitting_and_witness_loop
    path: Planning/node_0_1_certainty_rungs_and_solver/node_0_1_1_seam_splitting_and_witness_loop/CORE_0_1_1_seam_splitting_and_witness_loop.md
super_node:
    name: certainty_rungs_and_solver
    path: ../CORE_0_1_certainty_rungs_and_solver.md
sub_nodes:
    - name: enforce_tv_operating_envelope
      designation: code (function)
      in_file: true
    - name: query_distinguishing_witness
      designation: code (function)
      in_file: true
---

# CORE 0_1_1 — seam_splitting_and_witness_loop

## metadata

- **id:** graph_model.certainty_rungs_and_solver.seam_splitting_and_witness_loop
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [certainty_rungs_and_solver](../CORE_0_1_certainty_rungs_and_solver.md)

## sub_nodes

- enforce_tv_operating_envelope — code (function) *(has_core: false)*
- query_distinguishing_witness — code (function) *(has_core: false)*

## definition

Replaces `m3c_synthesis_probing.py`'s freeform LLM multiple-choice guessing in `graph_model_v2_lossless.py` with complexity-bounded seam splitting, `M4` calculator-verified step traces, and active `distinguishing_witness` version-space bisection.
