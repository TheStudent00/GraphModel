---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_coverage_completeness_axis
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: compute_coverage_completeness_axis
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_7_compute_coverage_completeness_axis/CORE_0_5_0_3_7_compute_coverage_completeness_axis.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_7 — compute_coverage_completeness_axis

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_coverage_completeness_axis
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

Axis 5 (`COV`) deterministic evaluator quantifying verification depth from `passed_checks`, `total_checks`, `pool_size`, `boundary_categories_covered`, and `is_exhaustive_proof`. Distinguishes exhaustive formal proofs (`1.00`) and version-space collapse (`0.96`) from sparse happy-path checks (`0.35`, `CONSISTENT_SPARSE`) and untested priors (`0.15`).

## rcg_reads_and_writes

- **Reads:** Embedded JSON metrics (`pool_passed`, `pool_total`, `n_probes`, `passed`, `total`, `boundary_categories`) or explicit call arguments from `M4` Laboratory and `RCGConnectorRegistry`.
- **Writes:** Supplies `(coverage_u, coverage_tier)` to `evaluate_multi_axis_input_certainty`, promoting `VERSION_SPACE_COLLAPSED` profiles (`gain >= 1.95`) while capping sparse `CONSISTENT_SPARSE` profiles (`gain <= 1.45`).

## algorithm_and_branching

1. If `is_exhaustive_proof` or `kind in ("spec_axiom", "solver_proven_solution")`: return `(1.00, "EXHAUSTIVE_PROVEN")`.
2. If `kind in ("lab_counterexample", "failure_witness", "solver_refutation", "trimmed_tree_refutation")`: return `(1.00, "EXACT_WITNESS_BOUNDARY")`.
3. Compute `passed = max(0, int(passed_checks or 0))`, `total = max(0, int(total_checks or 0))`, `eff_n = max(total, max(0, int(pool_size or 0)))`, `bcov = max(0, int(boundary_categories_covered or 0))`.
4. Check collapse threshold: if `(eff_n >= 100 or (eff_n >= 30 and bcov >= 4)) and (passed >= eff_n or total == 0)` -> return `(0.96, "VERSION_SPACE_COLLAPSED")`.
5. If `eff_n >= 15 or bcov >= 3` -> return `(0.72, "MODERATE_BOUNDARY_PROBED")`.
6. If `eff_n > 0` -> return `(0.35, "CONSISTENT_SPARSE")`.
7. Otherwise -> return `(0.15, "UNTESTED_ZERO_COVERAGE")`.

## edge_cases_and_invariants

- **Zero-Test Pool Guard:** When `pool_size=0` and `total_checks=0`, `eff_n == 0` routes cleanly to `(0.15, "UNTESTED_ZERO_COVERAGE")`.
- **Partial Failures in Large Pools:** If `eff_n >= 100` and `total > 0` with `passed < eff_n`, condition 4 fails and drops to `MODERATE_BOUNDARY_PROBED` (`0.72`), preventing failed large pools from claiming `VERSION_SPACE_COLLAPSED`.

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
  - name: pool_size
    type: int
    default: 0
  - name: boundary_categories_covered
    type: int
    default: 0
  - name: is_exhaustive_proof
    type: bool
    default: false
outputs:
  - name: coverage_u
    type: float
  - name: coverage_tier
    type: str
raises: []
co_nodes:
  - evaluate_multi_axis_input_certainty
  - compute_direct_empirical_axis
sub_nodes: []
```

**Python Signature:**
```python
def compute_coverage_completeness_axis(
    source_kind: str,
    *,
    passed_checks: int = 0,
    total_checks: int = 0,
    pool_size: int = 0,
    boundary_categories_covered: int = 0,
    is_exhaustive_proof: bool = False,
) -> Tuple[float, str]:
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
