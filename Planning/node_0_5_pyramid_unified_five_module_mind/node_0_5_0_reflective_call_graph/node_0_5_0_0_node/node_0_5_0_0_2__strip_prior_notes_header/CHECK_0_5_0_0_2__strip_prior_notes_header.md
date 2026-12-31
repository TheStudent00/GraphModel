---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node._strip_prior_notes_header.check
---

# CHECK 0_5_0_0_2 — _strip_prior_notes_header

1. Verify `_strip_prior_notes_header` removes both `--- PRIOR NOTES & DEFINITIONS ---` and `Prior Notes & Definitions:` blocks (including `Defined Terms:`, `Prior Notes:`, and `- ` / `* ` bullets).
2. Verify user prompt lines after the blank separator (and `--- Section Text ---` lines) are preserved verbatim.
3. Verify `extract_and_register_glossary_definitions` on `attach_core_front_door_context(prompt)['enriched_text']` ingests `0` duplicate terms.
