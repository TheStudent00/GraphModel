---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.extract_overview_concepts_and_glossary.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.extract_overview_concepts_and_glossary

1. Harness metadata lines (`run_id`, `checkpoint`, `timeout`, `seed`, `model_id`, `work_dir`) are excluded from returned `glossary_pairs` (`0` harness keys polluted).
2. Multi-line colon-heading glossary definitions (`Term:\n  bullet 1\n  bullet 2`) retain all continuation lines without truncating at the trailing colon.
3. Every `DEFINE`, `def`/`class`, `Rule:`/`Contract:`/`Invariant:`, and markdown heading yields a uniquely slugged `@rcg/input_analysis/concept/<slug>` record with accurate `is_spec_locked` grounding.
