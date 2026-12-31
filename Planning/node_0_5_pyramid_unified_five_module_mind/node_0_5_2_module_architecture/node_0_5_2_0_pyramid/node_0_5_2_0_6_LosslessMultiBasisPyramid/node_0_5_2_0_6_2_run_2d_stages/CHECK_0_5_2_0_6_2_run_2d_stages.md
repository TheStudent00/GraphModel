---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.run_2d_stages.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.run_2d_stages

1. For `n_sec in (1, 2, 3, 4, 5, 8)` and `local_depth in (0, 1, 2)`, `len(local_down_layers[-1]) == n_sec` and `apex_handle` is valid.
2. With `local_depth=0`, `counts['local_up'] == 0` and `counts['local_down'] == 0` while `Global Up` and `Global Down` execute full halving/broadcast.
3. Every `Local Down` `lvl == 1` op anchors on `l0_handles[idx].latent_id`.
