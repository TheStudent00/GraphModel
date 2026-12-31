---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_external_axiom_axis
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: compute_external_axiom_axis
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_5_compute_external_axiom_axis/CORE_0_5_0_3_5_compute_external_axiom_axis.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_5 — compute_external_axiom_axis

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_external_axiom_axis
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [certainty](../CORE_0_5_0_3_certainty.md)

## sub_nodes

*(none — leaf node)*

## definition

Axis 3 (`AXIOM`) deterministic evaluator scoring external grounded axioms: locked specification contracts (`LOCKED_SPEC_AXIOM = 1.00`), mechanical solver proofs (`PROVABLE_SOLVER_SOLUTION = 1.00`), and verified standard-library facts (`VERIFIED_STDLIB_FACT = 0.98`), returning `(0.00, "NONE")` for empirical, partial, or unverified items.

## rcg_reads_and_writes

- **Reads:** `source_kind` and boolean axiom flags (`is_spec_locked`, `is_solver_proven`, `is_stdlib_fact`) from `PlanPlanNodeSpec`, `RCGConnector.base_certainty_profile`, or `infer_and_annotate_context_item`.
- **Writes:** Supplies `(axiom_u, axiom_tier)` to `evaluate_multi_axis_input_certainty`; when `axiom_u >= 0.98`, forces ground-truth dominance (`gain >= 1.95`, or `>= 2.45` with constructive local-scope proof) unless overridden by Axis 4 (`scope`).

## algorithm_and_branching

1. Normalize `kind = str(source_kind or "").strip()`.
2. If `kind == "spec_axiom" or is_spec_locked`: return `(1.00, "LOCKED_SPEC_AXIOM")`.
3. If `kind == "solver_proven_solution" or is_solver_proven`: return `(1.00, "PROVABLE_SOLVER_SOLUTION")`.
4. If `kind == "stdlib_fact" or is_stdlib_fact`: return `(0.98, "VERIFIED_STDLIB_FACT")`.
5. Otherwise return `(0.00, "NONE")`.

## edge_cases_and_invariants

- **Priority Precedence:** `spec_axiom` / `is_spec_locked` takes precedence over `solver_proven_solution`, which takes precedence over `stdlib_fact`.
- **Interaction with Axis 4 (Scope Override):** Even when `stdlib_fact` returns `(0.98, "VERIFIED_STDLIB_FACT")`, Axis 4 (`LOCAL_CONTRACT_OVERRIDDEN`) overrides composite certainty down to `<= 0.22` and `attention_gain <= 0.32` if a local node contract forbids the stdlib rule.

## design

```yaml
decorator: null
inputs:
  - name: source_kind
    type: str
  - name: is_spec_locked
    type: bool
    default: false
  - name: is_solver_proven
    type: bool
    default: false
  - name: is_stdlib_fact
    type: bool
    default: false
outputs:
  - name: axiom_u
    type: float
  - name: axiom_tier
    type: str
raises: []
co_nodes:
  - evaluate_multi_axis_input_certainty
  - compute_scope_applicability_axis
sub_nodes: []
```

**Python Signature:**
```python
def compute_external_axiom_axis(
    source_kind: str,
    *,
    is_spec_locked: bool = False,
    is_solver_proven: bool = False,
    is_stdlib_fact: bool = False,
) -> Tuple[float, str]:
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
