---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: mechanical_solvers
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_1_mechanical_solvers/CORE_0_5_3_1_mechanical_solvers.md
super_node:
    name: laboratory
    path: ../CORE_0_5_3_laboratory.md
sub_nodes:
    - name: dispatch_shared_solver_board
      designation: code (method)
      has_core: false
    - name: emit_distinguishing_witness
      designation: code (method)
      has_core: false
---

# CORE 0_5_3_1 — mechanical_solvers

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [laboratory](../CORE_0_5_3_laboratory.md)

## sub_nodes

- dispatch_shared_solver_board — code (method) *(has_core: false)*
- emit_distinguishing_witness — code (method) *(has_core: false)*

## definition

Zero-LLM mechanical data synthesis and cyclic solver board substrate (`Research/pyramid_graph_model/laboratory/mechanical_solvers.py`). Couples `AutoDataSynthesizer` and `SharedSolverBoard` to probe boundary conditions, emit distinguishing `(input -> output / exception)` witnesses as sacred `Rung 0` facts, and supply negative constraints into `M3B` `Way UP` slots.

## solver_board_invariants

1. **Zero-LLM Boundary Probing:** Generates boundary inputs and differential probes deterministically without neural inference (`m4_llm_calls == 0`).
2. **Sacred Witness Emission:** Registers distinguishing witnesses directly into `ActiveRCGCircuit` (`[0_5_0_2]`) prior to `M4` envelope reply.

## co_node_boundaries

- **Upstream Premises:** Target contracts and data schemas from `[0_5_0]`; execution harness from `code_runner` (`[0_5_3_0]`).
- **Co-Nodes:** Feeds `blame_and_verdict` (`[0_5_3_2]`) and `belief_revision` (`[0_5_0_4]`).
- **Downstream Dependents:** Supplies empirical solver witnesses to `M3B` (`[0_5_4_2_1]`) via `@rcg/...` refs.

## design

```yaml
inline:
  dispatch_shared_solver_board:
    designation: code (method)
    description: "Coordinates zero-LLM AutoDataSynthesizer and SharedSolverBoard probes over dereferenced node contracts."
  emit_distinguishing_witness:
    designation: code (method)
    description: "Emits deterministic (input -> output / exception) distinguishing witnesses into the Active RCG as Rung 0 evidence."
```

Phase B target: `Research/pyramid_graph_model/laboratory/mechanical_solvers.py`.
