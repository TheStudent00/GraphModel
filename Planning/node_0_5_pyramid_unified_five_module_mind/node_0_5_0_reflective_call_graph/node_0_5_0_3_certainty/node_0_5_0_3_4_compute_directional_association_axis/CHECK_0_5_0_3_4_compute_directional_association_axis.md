---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_directional_association_axis.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_directional_association_axis

1. **1-Hop, 2-Hop, Falsified & Isolated Tiers:** Assert `1-HOP_VERIFIED_PREMISE` (`>= 0.85`) when linked to a solved/`verified_rung0` `co_node`; assert `2-HOP_ANCHORED` with exact `round(0.95 * (0.82 ** 2), 4) == 0.6388` over 2-hop `calls` + `sub_node_of`; assert `FALSIFIED_UPSTREAM` (`<= 0.20`) on an incoming `falsifies` edge; and assert `(0.20, "ISOLATED_UNANCHORED")` when `circuit=None`.
