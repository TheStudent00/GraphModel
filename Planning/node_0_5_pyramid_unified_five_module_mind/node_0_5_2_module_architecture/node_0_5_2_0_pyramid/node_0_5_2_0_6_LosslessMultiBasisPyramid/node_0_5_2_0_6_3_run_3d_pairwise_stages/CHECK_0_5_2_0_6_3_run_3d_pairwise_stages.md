---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.run_3d_pairwise_stages.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.run_3d_pairwise_stages

1. In `anchor_3d`, only row `0` generates pairwise grid ops and `relevance_gains` populates both `0<-j` and `sec_j`.
2. In `block_3d`/`directed_3d`, every `(i, j)` pair with `score < distractor_sim_threshold` receives gain `0.02` and is filtered when higher-gain pairs exist.
3. Final `anchored_leaves` always receive an explicit ResNet `z=0` skip anchored on `l0_handles[idx]`.
