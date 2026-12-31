---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.BeliefAtom.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.BeliefAtom

1. **Clamping, Sacredness & Rung Band:** Verify `BeliefAtom("a", f, 1.4).certainty == 1.0`, `BeliefAtom("b", f, -0.2).certainty == 0.0`, `BeliefAtom("r0", f, 0.5, sacred=True).is_hard is True`, `BeliefAtom("r0", f, 0.5, sacred=True).rung_band == 0`, and `BeliefAtom("m3a", f, 0.30, sacred=False).is_hard is False` with `rung_band == 3`.
