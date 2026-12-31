---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_direct_empirical_axis
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: compute_direct_empirical_axis
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_3_compute_direct_empirical_axis/CORE_0_5_0_3_3_compute_direct_empirical_axis.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_3 — compute_direct_empirical_axis

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_direct_empirical_axis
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

Axis 1 (`DIRECT`) deterministic evaluator mapping `source_kind` and sandbox/solver check counts `(passed_checks, total_checks)` to `(direct_u, direct_tier)`. Enforces clean separation between `Rung 0` empirical proofs (`1.00`), `structural-only` / partial checks (`< 0.70`), advisory `M3A` diagnoses (`0.30`), and solver/lab refutations (where the refuting witness carries `(1.00, 'SOLVER_REFUTED')` while falsified candidate code carries validity `0.0`).

## rcg_reads_and_writes

- **Reads:** `source_kind`, `passed_checks`, `total_checks`, `verified_rung0`, `solver_refuted` extracted from `ActiveRCGCircuit` nodes, `M4` `CallableProfile`/`BehavioralVerificationResult` (`stage_reached`), and `RCGConnector` `default_source_kind`.
- **Writes:** Supplies `(direct_u, direct_tier)` to `evaluate_multi_axis_input_certainty` and `MultiAxisInputCertainty`.

## algorithm_and_branching

1. Normalize `kind = str(source_kind or "unverified_context").strip()`, `passed = max(0, int(passed_checks))`, `total = max(0, int(total_checks))`.
2. Check exact deterministic branches in order:
   - `kind in ("lab_counterexample", "failure_witness") or verified_rung0` -> `(1.00, "PROVEN_OBSERVATION")`
   - `kind in ("solver_refutation", "trimmed_tree_refutation") or solver_refuted` -> `(1.00, "SOLVER_REFUTED")`
   - `kind == "solver_proven_solution"` -> `(1.00, "PROVEN_OBSERVATION")`
   - `kind == "callable_profile"`: if `total > 0 and passed == total` -> `(0.96, "PROVEN_OBSERVATION")`; else `beta_u = (passed + 1.0) / (total + 2.0)` -> `(round(max(0.45, min(0.92, beta_u)), 4), "TESTED_PARTIAL")`
   - `kind == "negative_constraint"` -> `(0.92, "SOLVER_REFUTED")`
   - `total > 0` -> `beta_u = (passed + 1.0) / (total + 2.0)` -> `(round(max(0.0, min(1.0, beta_u)), 4), "TESTED_PARTIAL")`
   - `kind == "m3a_diagnosis"` -> `(0.30, "UNVERIFIED_HYPOTHESIS")`
   - `kind in ("spec_axiom", "stdlib_fact")` -> `(0.95, "PROVEN_OBSERVATION")`
   - `kind == "partial_sub_node"` -> `(0.60, "TESTED_PARTIAL")` (strictly `< 0.70` structural-only/partial bound)
   - `kind == "conode_contract"` -> `(0.55, "TESTED_PARTIAL")`
   - default fallback -> `(0.28, "UNVERIFIED_HYPOTHESIS")`.
3. When `M4` reports `stage_reached == "structural_only"` (syntax/signature-only without behavioral suite execution) or `kind == "falsified_candidate"`, clamp candidate direct certainty strictly `< 0.70` (or `0.0` when solver-refuted as a candidate).

## edge_cases_and_invariants

- **Anti-Rubber-Stamp `structural-only` Cap:** Syntax-only or `partial_sub_node` items never exceed `0.60` (`< 0.70`) and never receive `verified_rung0=True`, preventing untested stubs from masquerading as `Rung 0`.
- **Negative Inputs:** Negative `passed_checks` or `total_checks` are clamped to `0` so Laplace smoothing `(passed + 1)/(total + 2)` never divides by zero or produces values outside `[0.0, 1.0]`.
- **M3A Advisory Isolation:** `m3a_diagnosis` always scores `(0.30, "UNVERIFIED_HYPOTHESIS")` regardless of surrounding prose.

## design

```yaml
decorator: null
inputs:
  - name: source_kind
    type: str
  - name: passed_checks
    type: int
    default: 0
  - name: total_checks
    type: int
    default: 0
  - name: verified_rung0
    type: bool
    default: false
  - name: solver_refuted
    type: bool
    default: false
outputs:
  - name: direct_u
    type: float
  - name: direct_tier
    type: str
raises: []
co_nodes:
  - evaluate_multi_axis_input_certainty
  - compute_coverage_completeness_axis
sub_nodes: []
```

**Python Signature:**
```python
def compute_direct_empirical_axis(
    source_kind: str,
    *,
    passed_checks: int = 0,
    total_checks: int = 0,
    verified_rung0: bool = False,
    solver_refuted: bool = False,
) -> Tuple[float, str]:
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
