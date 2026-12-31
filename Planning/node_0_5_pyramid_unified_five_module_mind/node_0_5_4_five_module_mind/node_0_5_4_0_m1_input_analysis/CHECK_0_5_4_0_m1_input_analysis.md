---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis

1. **Rules-vs-Verbatim-Data Isolation & Write-Before-Send Gate:** Inline JSON/JSONL/CSV/worked-example blocks and external data paths isolate cleanly into `@rcg/input_analysis/data/<name>` nodes; `M1` completes Write-Before-Send (`sub_node_of`, `co_node_of`, `specifies`, `data_for`, live `RCG 2` handles) and emits strictly `RCGReferenceEnvelope` `@rcg/...` refs passing `assert_reference_only_envelope`.
2. **Raw `M1` Intermediate-Artifact Inspection Gate:** On every live run, inspect `stage_01_m1_overview.json` and `ActiveRCGCircuit` headers/connectors to confirm: (a) `0` harness metadata keys polluted the glossary, (b) `0` multi-line colon-heading definitions were truncated at a trailing colon, (c) every registered `M1` glossary term carries a live `RCG 2` handle (`latent_ids > 0`), and (d) extracted concepts cover every specification section faithfully without task leaks.
