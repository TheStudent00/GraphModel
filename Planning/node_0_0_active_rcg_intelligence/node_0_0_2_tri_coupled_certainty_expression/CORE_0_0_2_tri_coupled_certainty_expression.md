---
id: graph_model.active_rcg_intelligence.tri_coupled_certainty_expression
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: tri_coupled_certainty_expression
    path: Planning/node_0_0_active_rcg_intelligence/node_0_0_2_tri_coupled_certainty_expression/CORE_0_0_2_tri_coupled_certainty_expression.md
super_node:
    name: active_rcg_intelligence
    path: ../CORE_0_0_active_rcg_intelligence.md
sub_nodes:
    - name: compute_rung_and_inertia
      designation: code (function)
      in_file: true
    - name: apply_kv_certainty_gain_gate
      designation: code (function)
      in_file: true
    - name: compute_node_plasticity_multiplier
      designation: code (function)
      in_file: true
---

# CORE 0_0_2 — tri_coupled_certainty_expression

## metadata

- **id:** graph_model.active_rcg_intelligence.tri_coupled_certainty_expression
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [active_rcg_intelligence](../CORE_0_0_active_rcg_intelligence.md)

## sub_nodes

- compute_rung_and_inertia — code (function) *(has_core: false)*
- apply_kv_certainty_gain_gate — code (function) *(has_core: false)*
- compute_node_plasticity_multiplier — code (function) *(has_core: false)*

## definition

Couples `rcg_epistemic_engine.py`'s non-LLM statistical certainty and blast-radius quantities directly to neural attention dynamics and per-node gradient plasticity along a smooth, strictly monotonic differentiable certainty continuum rather than passive metadata or hard step jumps.

## continuous_certainty_formulation

1. **Human Band Shorthand vs. Physical Continuum:** Priority bands `Rung 0`..`Rung 3` serve strictly as human-readable shorthand labels; physically, `compute_rung_and_inertia` maps normalized statistical certainty $u \in [0, 1]$ through a monotonic stepping sine wave:
   $$f(u) = u - \frac{\alpha}{2\pi N}\sin(2\pi N u), \qquad 0 \le \alpha < 1$$
   with strictly positive derivative everywhere:
   $$f'(u) = 1 - \alpha\cos(2\pi N u) \ge 1 - \alpha > 0.$$
2. **Soft Plateau Terraces & Non-Vanishing Ramps:** The $N$ oscillations form soft plateau terraces corresponding to the priority bands (`Rung 0`..`Rung 3`) where settled beliefs experience gentle restoring curvature, separated by smooth differentiable transition ramps so optimization gradients never vanish or hit hard discontinuities.
3. **Tri-Coupled Expression:** `apply_kv_certainty_gain_gate` modulates KV-prefix attention gains smoothly via $f(u)$, while `compute_node_plasticity_multiplier` scales per-node learning rates cleanly along $1 - f(u)$ while preserving nonzero gradient flow $f'(u) \ge 1 - \alpha > 0$ across band boundaries.
