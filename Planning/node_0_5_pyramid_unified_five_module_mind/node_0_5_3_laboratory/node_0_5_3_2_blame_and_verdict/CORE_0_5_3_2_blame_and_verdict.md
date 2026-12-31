---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: blame_and_verdict
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_2_blame_and_verdict/CORE_0_5_3_2_blame_and_verdict.md
super_node:
    name: laboratory
    path: ../CORE_0_5_3_laboratory.md
sub_nodes:
    - name: exclude_exception_class_symbols
      designation: code (function)
      has_core: false
    - name: classify_structural_vs_behavioral_tier
      designation: code (function)
      has_core: false
    - name: route_implicated_subnode_blame
      designation: code (method)
      has_core: false
    - name: stamp_rung0_observation
      designation: code (method)
      has_core: false
---

# CORE 0_5_3_2 — blame_and_verdict

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [laboratory](../CORE_0_5_3_laboratory.md)

## sub_nodes

- exclude_exception_class_symbols — code (function) *(has_core: false)*
- classify_structural_vs_behavioral_tier — code (function) *(has_core: false)*
- route_implicated_subnode_blame — code (method) *(has_core: false)*
- stamp_rung0_observation — code (method) *(has_core: false)*

## definition

Zero-LLM empirical verdict classifier, sacred `Rung 0` stamper, and typed `RCGConnector` blame router (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`). Prevents exception classes from distorting helper verification, enforces anti-rubber-stamp `structural-only` certainty separation (`<0.70` vs. behavioral `~0.92`), stamps `Rung 0` truth (`DIRECT=1.00`), and writes `blames_sub_node` connectors straight to culprit `sub_node`s.

## verdict_and_blame_invariants

1. **Exception-Class Exclusion (`exclude_exception_class_symbols`):** Ensures custom exception classes are verified structurally without falsely flagging missing behavioral `IO_CASES`.
2. **Anti-Rubber-Stamp `structural-only` Enforcement (`classify_structural_vs_behavioral_tier`):** Never awards behavioral certainty (`~0.92` / `>=0.85`) to a behavioral helper `sub_node` that only ran syntax/AST/arity structural checks (`STRUCTURAL_OOP_PASS`). Either real `M3C` `IO_CASES` / `M1` worked examples execute against the helper, OR syntax-only passes carry `structural_only=True` in a lower structural certainty tier (`<0.70`) with behavioral verification marked pending at `super_node` integration.
3. **Typed `RCGConnector` Blame Routing (`route_implicated_subnode_blame`):** When an integrating `super_node` fails because an invoked `sub_node` helper returned malformed data or raised an unexpected error (confirmed by traceback, execution witness, or Repair Report diagnosis), writes the counterexample and `blames_sub_node` / call-dependency `RCGConnector` edge directly into `ActiveRCGCircuit` (`[0_5_0_2]`) and returns its `@rcg/...` blame reference inside `RCGReferenceEnvelope` so `M2` routes repair directly to the culprit `sub_node` before re-testing the `super_node`.
4. **Sacred `Rung 0` Truth (`stamp_rung0_observation`):** Stamps verified `(input -> output / exception)` observations at `DIRECT=1.00`, strictly separate from advisory `M3A` structural diagnoses (`DIRECT=0.30`).

## co_node_boundaries

- **Upstream Premises:** Execution traces from `code_runner` (`[0_5_3_0]`) and solver witnesses from `mechanical_solvers` (`[0_5_3_1]`).
- **Co-Nodes:** Invokes `belief_revision` (`[0_5_0_4]`) and writes `blames_sub_node` edges into `connector` (`[0_5_0_1]`) / `active_circuit` (`[0_5_0_2]`).
- **Downstream Dependents:** Emits `@rcg/...` verdict and blame references returned by `m4_laboratory_verification` (`[0_5_4_3]`).

## design

```yaml
inline:
  exclude_exception_class_symbols:
    designation: code (function)
    description: "Filters exception-class symbols from behavioral helper verification queues so data-only error types are not misclassified as unexecuted helpers."
  classify_structural_vs_behavioral_tier:
    designation: code (function)
    description: "Enforces anti-rubber-stamp separation: marks syntax-only passes structural_only=True (<0.70) rather than awarding behavioral certainty (~0.92)."
  route_implicated_subnode_blame:
    designation: code (method)
    description: "Writes counterexample and blames_sub_node RCGConnector edge into ActiveRCGCircuit when a super_node fails inside an invoked sub_node."
  stamp_rung0_observation:
    designation: code (method)
    description: "Stamps sacred Rung 0 empirical (input -> output / exception) truth (DIRECT=1.00) onto verified RCG nodes, separate from advisory M3A diagnoses."
```

Phase B target: `Research/pyramid_graph_model/laboratory/blame_and_verdict.py`.
