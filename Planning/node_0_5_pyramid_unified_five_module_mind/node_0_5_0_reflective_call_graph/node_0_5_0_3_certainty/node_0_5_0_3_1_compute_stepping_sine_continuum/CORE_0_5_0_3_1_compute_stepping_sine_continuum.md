---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_stepping_sine_continuum
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: compute_stepping_sine_continuum
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_1_compute_stepping_sine_continuum/CORE_0_5_0_3_1_compute_stepping_sine_continuum.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_1 — compute_stepping_sine_continuum

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_stepping_sine_continuum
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

Projects raw composite certainty $u \in [0, 1]$ through the smooth, strictly monotonic stepping-sine continuum $f(u) = u - \frac{\alpha}{2\pi N}\sin(2\pi N u)$ ($0 \le \alpha < 1$, default $\alpha = 0.65$, $N = 4$), alongside its analytic derivative `continuum_derivative(u, alpha=0.65, num_rungs=4)` ($f'(u) = 1 - \alpha\cos(2\pi N u) \ge 1 - \alpha > 0$) and priority-band shorthand `rung_band_from_u(u)` (`Rung 0..3`).

## rcg_reads_and_writes

- **Reads:** Scalar composite certainty `u` computed by `evaluate_multi_axis_input_certainty`, `WarmHeader.certainty`, or `BeliefAtom.certainty`.
- **Writes:** Produces `certainty_f` on `MultiAxisInputCertainty`, `TriCoupledState` (`inertia = f(u)`, `plasticity_shield = 1.0 - f(u)`, `attention_gain = 0.25 + 1.75 * f(u)`), and feeds `certainty_to_attention_gain` (`[0_5_0_3_2]`) and `continuous_stiffness_weight` (`[0_5_0_4_2]`).

## algorithm_and_branching

1. Clamp inputs: `uc = max(0.0, min(1.0, float(u)))`, `n = max(1, int(num_rungs))`, `a = max(0.0, min(0.99, float(alpha)))`.
2. Compute `val = uc - (a / (2.0 * math.pi * n)) * math.sin(2.0 * math.pi * n * uc)` and clamp return value to `[0.0, 1.0]`.
3. Compute derivative in `continuum_derivative`: `1.0 - a * math.cos(2.0 * math.pi * n * uc)`.
4. Map human priority shorthand in `rung_band_from_u(u)`: `uc >= 0.875 -> 0` (`Rung 0`), `uc >= 0.625 -> 1` (`Rung 1`), `uc >= 0.375 -> 2` (`Rung 2`), else `3` (`Rung 3`).

## edge_cases_and_invariants

- **Strict Monotonicity Guard:** Clamping `alpha <= 0.99` guarantees $f'(u) \ge 1 - 0.99 = 0.01 > 0$ everywhere (at default `alpha=0.65`, $f'(u) \ge 0.35 > 0$), eliminating zero-gradient plateaus or sign reversals.
- **Endpoint Fixity:** At $u = 0.0$ and $u = 1.0$, $\sin(2\pi N u) = 0$, so $f(0) = 0.0$ and $f(1) = 1.0$ exactly.
- **Zero Hard-Step Artifacts:** `rung_band_from_u` is purely a reporting label; physics and solver stiffness flow exclusively through continuous $f(u)$.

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
outputs:
  - name: certainty_f
    type: float
raises: []
co_nodes:
  - certainty_to_attention_gain
  - evaluate_multi_axis_input_certainty
  - continuous_stiffness_weight
sub_nodes: []
```

**Python Signatures:**
```python
def compute_stepping_sine_continuum(u: float, alpha: float = 0.65, num_rungs: int = 4) -> float:
    # Compat alias: stepping_certainty_continuum(u, alpha=0.65, num_rungs=4)
def continuum_derivative(u: float, alpha: float = 0.65, num_rungs: int = 4) -> float:
def rung_band_from_u(u: float) -> int:
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/functional_v1/epistemic_rcg_adapter.py`).
