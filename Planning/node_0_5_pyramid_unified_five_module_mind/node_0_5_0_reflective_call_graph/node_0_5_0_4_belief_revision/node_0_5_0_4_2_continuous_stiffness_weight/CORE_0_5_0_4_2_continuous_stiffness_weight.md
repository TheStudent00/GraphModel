---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.continuous_stiffness_weight
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: continuous_stiffness_weight
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_4_belief_revision/node_0_5_0_4_2_continuous_stiffness_weight/CORE_0_5_0_4_2_continuous_stiffness_weight.md
super_node:
    name: belief_revision
    path: ../CORE_0_5_0_4_belief_revision.md
sub_nodes: []
---

# CORE 0_5_0_4_2 — continuous_stiffness_weight

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.continuous_stiffness_weight
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [belief_revision](../CORE_0_5_0_4_belief_revision.md)

## sub_nodes

*(none — leaf node)*

## definition

Maps continuous certainty $u \in [0, 1]$ through the smooth stepping-sine continuum $f(u)$ (`[0_5_0_3_1]`) into a strictly monotonic positive integer MaxSAT penalty weight `max(1, int(round(100.0 * (base_scale ** (4.0 * f_u)))))`, guaranteeing higher-certainty beliefs strictly outweigh speculative clusters in Z3 `Optimize` without discontinuous step jumps.

## rcg_reads_and_writes

- **Reads:** `BeliefAtom.certainty` and `stepping_certainty_continuum(u, alpha=0.65, num_rungs=4)` from `certainty` (`[0_5_0_3_1]`).
- **Writes:** Supplies `weight` arguments to `z3.Optimize.add_soft(ind, weight=w, id="certainty_continuum")` and `MaxSATRevisionResult.stiffness_weights`.

## algorithm_and_branching

1. Project `f_u = stepping_certainty_continuum(u, alpha=alpha, num_rungs=num_rungs)` (`f_u in [0.0, 1.0]`).
2. Compute exponential integer weight `max(1, int(round(100.0 * (float(base_scale) ** (4.0 * f_u)))))`.
3. At default `base_scale=10.0`: `u=0.0` yields `100`, `u=0.5` yields `~10_000`, `u=1.0` yields `1_000_000`.

## edge_cases_and_invariants

- **Positive Integer Z3 Requirement:** `max(1, int(round(...)))` ensures Z3 `Optimize.add_soft` never receives `0` or negative/float weights.
- **Strict Exponential Dominance:** Because $f'(u) \ge 1 - \alpha > 0$, exponential scaling over $4 \cdot f(u)$ ensures a higher-rung assumption outweighs multiple lower-rung guesses while preserving smooth within-band ordering.

## design

```yaml
decorator: null
inputs:
  - name: u
    type: float
  - name: alpha
    type: float
    default: 0.65
  - name: num_rungs
    type: int
    default: 4
  - name: base_scale
    type: float
    default: 10.0
outputs:
  - name: weight
    type: int
raises: []
co_nodes:
  - compute_stepping_sine_continuum
  - revise_stratified_beliefs
sub_nodes: []
```

**Python Signature:**
```python
def continuous_stiffness_weight(
    u: float,
    alpha: float = 0.65,
    num_rungs: int = 4,
    base_scale: float = 10.0,
) -> int:
```

Phase B target: `Research/pyramid_graph_model/rcg/belief_revision.py` (compat: `Research/proto_graph_model/stratified_maxsat.py`).
