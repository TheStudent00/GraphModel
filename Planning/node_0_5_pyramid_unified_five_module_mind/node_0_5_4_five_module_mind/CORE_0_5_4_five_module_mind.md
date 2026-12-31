---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
node:
    name: five_module_mind
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/CORE_0_5_4_five_module_mind.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: m1_input_analysis
      path: node_0_5_4_0_m1_input_analysis/CORE_0_5_4_0_m1_input_analysis.md
    - name: m2_operations_coordination
      path: node_0_5_4_1_m2_operations_coordination/CORE_0_5_4_1_m2_operations_coordination.md
    - name: m3_code_implementation
      path: node_0_5_4_2_m3_code_implementation/CORE_0_5_4_2_m3_code_implementation.md
    - name: m4_laboratory_verification
      path: node_0_5_4_3_m4_laboratory_verification/CORE_0_5_4_3_m4_laboratory_verification.md
    - name: m5_final_delivery
      path: node_0_5_4_4_m5_final_delivery/CORE_0_5_4_4_m5_final_delivery.md
    - name: orchestrator
      path: node_0_5_4_5_orchestrator/CORE_0_5_4_5_orchestrator.md
---

# CORE 0_5_4 — five_module_mind

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind
- **level:** 2
- **status:** draft
- **designation:** grouping
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- [m1_input_analysis](node_0_5_4_0_m1_input_analysis/CORE_0_5_4_0_m1_input_analysis.md) — `M1` Input Analysis module (`Research/pyramid_graph_model/mind/m1_input_analysis.py`; compat `lossless_trinity_pyramid.py`).
- [m2_operations_coordination](node_0_5_4_1_m2_operations_coordination/CORE_0_5_4_1_m2_operations_coordination.md) — `M2` Operations Coordinating subsystem combining the `ChronologyInertGate` ($g=0.0$) wave coordinator (`[0_5_4_1_0]`) with all three dedicated `local_depth=0` reference-only liaisons: `implementation_liaison` (`[0_5_4_1_1]`), `laboratory_liaison` (`[0_5_4_1_2]`), and `delivery_liaison` (`[0_5_4_1_3]`).
- [m3_code_implementation](node_0_5_4_2_m3_code_implementation/CORE_0_5_4_2_m3_code_implementation.md) — `M3` Code Implementation subsystem unifying `M3A` Two-Pass Ontology Planning (`[0_5_4_2_0]`), `M3B` Symmetry-Matched Code Building, On-Escalation Semantic Compound-Line Simplifier & AST-Block Repair Report 3D Pyramid (`[0_5_4_2_1]`), and `M3C` Node-Scoped Test Authoring (`[0_5_4_2_2]`).
- [m4_laboratory_verification](node_0_5_4_3_m4_laboratory_verification/CORE_0_5_4_3_m4_laboratory_verification.md) — Strictly zero-LLM `M4` Laboratory verification module (`Research/pyramid_graph_model/mind/m4_laboratory_verification.py`; compat `per_node_lab_verifier.py`).
- [m5_final_delivery](node_0_5_4_4_m5_final_delivery/CORE_0_5_4_4_m5_final_delivery.md) — Strictly zero-LLM `M5` Final Delivery, `PlanPlan` `RCG 1` Compiler, and Git-Backed `MindsEye` Meta-Telemetry (`Research/pyramid_graph_model/mind/m5_final_delivery.py`; compat `m5_delivery_report.py`, `planplan_rcg1_compiler.py`, `rcg_git_mindseye_telemetry.py`).
- [orchestrator](node_0_5_4_5_orchestrator/CORE_0_5_4_5_orchestrator.md) — Top-level `M1..M5` Five-Module Pyramid Mind orchestrator (`Research/pyramid_graph_model/mind/orchestrator.py`; compat `five_module_pyramid_mind.py`).

## definition

The Five-Module Mind (`M1` Input Analysis, `M2` Operations Coordination + 3 `local_depth=0` Liaisons, `M3` Code Implementation `[M3A/M3B/M3C]`, zero-LLM `M4` Laboratory Verification, zero-LLM `M5` Final Delivery) plus the top-level star/hub `orchestrator` (`[0_5_4_5]`).

## design

```yaml
sub_nodes:
  - m1_input_analysis
  - m2_operations_coordination
  - m3_code_implementation
  - m4_laboratory_verification
  - m5_final_delivery
  - orchestrator
```
