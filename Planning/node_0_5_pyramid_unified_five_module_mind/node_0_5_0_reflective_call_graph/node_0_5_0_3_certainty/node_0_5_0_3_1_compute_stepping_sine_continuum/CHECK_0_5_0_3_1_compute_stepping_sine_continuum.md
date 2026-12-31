---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_stepping_sine_continuum.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_stepping_sine_continuum

1. **Strict Monotonicity Sweep:** Sample 1,001 grid points `u in [0.0, 1.0]` with `alpha=0.65, num_rungs=4` and edge `alpha=0.99`; assert `f(u_{i+1}) > f(u_i)` for all `i`, `continuum_derivative(u) >= 1.0 - alpha - 1e-12 > 0`, `f(0.0) == 0.0`, and `f(1.0) == 1.0`.
2. **Rung Band Shorthand Thresholds:** Assert `rung_band_from_u(0.875) == 0`, `rung_band_from_u(0.8749) == 1`, `rung_band_from_u(0.625) == 1`, `rung_band_from_u(0.375) == 2`, and `rung_band_from_u(0.3749) == 3`.
