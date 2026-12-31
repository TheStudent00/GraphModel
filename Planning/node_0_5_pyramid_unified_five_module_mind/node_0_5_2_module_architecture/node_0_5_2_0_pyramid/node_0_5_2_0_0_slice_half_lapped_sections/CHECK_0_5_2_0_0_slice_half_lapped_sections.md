---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.slice_half_lapped_sections.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.slice_half_lapped_sections

1. Short text (`len <= section_size`) and empty string return single-element `[text]` without slicing.
2. With `overlap_ratio=0.5`, consecutive sections share exact middle half-blocks and preserve every newline and character of input.
3. Single lines longer than `section_size` split cleanly without exceeding `section_size`, and `overlap_ratio=0.99` terminates deterministically.
