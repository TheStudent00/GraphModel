---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.format_templated_leaf_section.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.format_templated_leaf_section

1. Empty `prior_rcg_summary` produces no `PRIOR NOTES & DEFINITIONS` header.
2. Pre-headered `prior_rcg_summary` injects the `E4b` caveat at most once and never duplicates the header across repeated merges.
3. `_merge_front_door_prior` deduplicates both text lines and `latent_ids` while preserving first-seen order.
