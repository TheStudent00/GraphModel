---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.grade_post_hoc_held_out.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.grade_post_hoc_held_out

1. Verify `grade_post_hoc_held_out` raises `RuntimeError` if any input item has `m5_delivered=False`.
2. Verify `Full + Part + Zero == N`, empty/failing code scores in `Zero`, and the rendered Markdown table uses the exact 6-column header `| Run | N | Pass % | Full | Part | Zero |` alongside GPU/precision metadata.
