---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.isolate_rules_vs_verbatim_data.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.isolate_rules_vs_verbatim_data

1. Fenced `json`, `jsonl`, `csv`, `examples`, and `data` blocks isolate into `@rcg/input_analysis/data/inline_*` nodes and are excluded from `cleaned_rules_text` while ````python``` ` function definitions remain intact in prose rules.
2. Markdown `Worked Examples` call lines and pipe-delimited markdown example tables outside fences extract into `worked_examples_*` artifacts with deduplicated per-symbol cases.
3. Referenced external `.json`/`.jsonl`/`.csv` paths emit `external_file` descriptors cleanly whether readable (`<= 524,288` bytes parsed) or missing (`OSError`-safe fallback).
