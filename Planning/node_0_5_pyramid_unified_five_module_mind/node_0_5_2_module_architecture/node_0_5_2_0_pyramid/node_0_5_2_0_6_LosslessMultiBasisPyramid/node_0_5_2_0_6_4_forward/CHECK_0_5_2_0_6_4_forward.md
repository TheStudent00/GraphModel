---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.forward.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.forward

1. Passing a `TwoRCGBridge` attaches matching glossary/prior notes and deduplicated `latent_ids` without duplicating headers.
2. Stale `prior_latent_ids` absent from `backend.local_handles` are safely skipped with zero backend errors.
3. Both `2d` and `anchor_3d`/`block_3d`/`directed_3d` paths populate `call_counts`, `elapsed_ms > 0`, `apex_handle`, and `len(leaf_handles) == len(sections)`.
