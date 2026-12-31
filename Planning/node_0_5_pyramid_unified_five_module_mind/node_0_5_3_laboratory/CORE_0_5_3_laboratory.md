---
id: graph_model.pyramid_unified_five_module_mind.laboratory
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
node:
    name: laboratory
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/CORE_0_5_3_laboratory.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: code_runner
      path: node_0_5_3_0_code_runner/CORE_0_5_3_0_code_runner.md
    - name: mechanical_solvers
      path: node_0_5_3_1_mechanical_solvers/CORE_0_5_3_1_mechanical_solvers.md
    - name: blame_and_verdict
      path: node_0_5_3_2_blame_and_verdict/CORE_0_5_3_2_blame_and_verdict.md
---

# CORE 0_5_3 — laboratory

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory
- **level:** 2
- **status:** draft
- **designation:** grouping
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- [code_runner](node_0_5_3_0_code_runner/CORE_0_5_3_0_code_runner.md) — Strictly zero-LLM deterministic code runner and structural checker (`Research/pyramid_graph_model/laboratory/code_runner.py`; compat `per_node_lab_verifier.py` + `general_lab_verifier.py`).
- [mechanical_solvers](node_0_5_3_1_mechanical_solvers/CORE_0_5_3_1_mechanical_solvers.md) — Zero-LLM mechanical data synthesis and cyclic solver board substrate (`Research/pyramid_graph_model/laboratory/mechanical_solvers.py`; compat `leaf_solver_witness_bridge.py` + `m4_lab_toolset.py`).
- [blame_and_verdict](node_0_5_3_2_blame_and_verdict/CORE_0_5_3_2_blame_and_verdict.md) — Zero-LLM empirical verdict classifier, sacred `Rung 0` stamper, upstream-first fault localizer, and typed `RCGConnector` blame router (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`; compat `per_node_lab_verifier.py` + `general_lab_verifier.py` + `m4_lab_toolset.py`).

## definition

Strictly zero-LLM (`m4_llm_calls == 0`) empirical verification substrate combining deterministic case execution (`[0_5_3_0]`), mechanical solver boards (`[0_5_3_1]`), and sacred `Rung 0` / `structural-only` / `blames_sub_node` verdict routing (`[0_5_3_2]`).

## design

```yaml
sub_nodes:
  - code_runner
  - mechanical_solvers
  - blame_and_verdict
```
