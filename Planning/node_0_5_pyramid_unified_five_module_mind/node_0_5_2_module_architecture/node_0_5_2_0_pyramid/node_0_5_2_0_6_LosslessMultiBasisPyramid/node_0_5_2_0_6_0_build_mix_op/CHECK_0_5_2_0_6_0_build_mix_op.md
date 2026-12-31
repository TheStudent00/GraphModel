---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.build_mix_op.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.build_mix_op

1. Output always sets `max_vecs == 0`, exact `anchor_id`, and exact `inputs` order.
2. Supplying `attention_gains` with mismatched length raises `ValueError`; matching length serializes as float list.
