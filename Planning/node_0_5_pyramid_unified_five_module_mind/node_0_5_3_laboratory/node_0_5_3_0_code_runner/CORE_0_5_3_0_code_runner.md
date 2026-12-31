---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: code_runner
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_0_code_runner/CORE_0_5_3_0_code_runner.md
super_node:
    name: laboratory
    path: ../CORE_0_5_3_laboratory.md
sub_nodes:
    - name: execute_behavioral_cases
      designation: code (method)
      has_core: false
    - name: run_structural_gates
      designation: code (function)
      has_core: false
    - name: capture_execution_traceback
      designation: code (function)
      has_core: false
---

# CORE 0_5_3_0 — code_runner

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.code_runner
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [laboratory](../CORE_0_5_3_laboratory.md)

## sub_nodes

- execute_behavioral_cases — code (method) *(has_core: false)*
- run_structural_gates — code (function) *(has_core: false)*
- capture_execution_traceback — code (function) *(has_core: false)*

## definition

Strictly zero-LLM deterministic code runner and structural checker (`Research/pyramid_graph_model/laboratory/code_runner.py`; compat `per_node_lab_verifier.py` + `general_lab_verifier.py`). Executes `M3C` `IO_CASES` and `M1` verbatim `@rcg/input_analysis/data/*` worked examples in isolation (`m4_llm_calls == 0`), runs AST/arity/import structural gates, and captures structured exception tracebacks for blame routing.

## runner_invariants

1. **Strictly Zero-LLM Execution (`m4_llm_calls == 0`):** Performs zero `generate()` or `mix_batch()` calls; executes only deterministic Python sandboxes, AST inspections, and behavioral assertions.
2. **Behavioral-First Execution:** Runs `M3C` behavioral `IO_CASES` and `M1` worked examples for both top-level entrypoints and behavioral helper `sub_node`s before reporting status, capturing exact `(input -> output / exception)` traces.

## co_node_boundaries

- **Upstream Premises:** Dereferenced candidate implementation, `M3C` `IO_CASES`, and `M1` `@rcg/input_analysis/data/*` refs.
- **Co-Nodes:** Pairs with `mechanical_solvers` (`[0_5_3_1]`) for probe witnesses and feeds `blame_and_verdict` (`[0_5_3_2]`).
- **Downstream Dependents:** Invoked by `m4_laboratory_verification` (`[0_5_4_3]`).

## design

```yaml
inline:
  execute_behavioral_cases:
    designation: code (method)
    description: "Executes M3C IO_CASES and M1 worked examples deterministically against candidate code with 0 LLM calls."
  run_structural_gates:
    designation: code (function)
    description: "Runs deterministic AST, signature, arity, and import hygiene checks returning STRUCTURAL_OOP_PASS or structural defects."
  capture_execution_traceback:
    designation: code (function)
    description: "Captures structured exception type, message, call frame, and offending sub_node symbol from failed executions."
```

Phase B target: `Research/pyramid_graph_model/laboratory/code_runner.py` (compat: `per_node_lab_verifier.py` + `general_lab_verifier.py`).
