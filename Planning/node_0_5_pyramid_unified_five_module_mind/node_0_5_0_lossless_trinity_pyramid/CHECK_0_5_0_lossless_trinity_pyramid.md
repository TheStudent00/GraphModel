---
id: graph_model.pyramid_unified_five_module_mind.lossless_trinity_pyramid.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.lossless_trinity_pyramid

1. **Canonical Prompt & Identity Parity:** Automated regression checks (`test_prompt_template_canon.py`) verify verbatim `V6` (`UP`), `B3` (`DOWN`), and `E4b` (`PRIOR NOTES & DEFINITIONS`, `Conflict:`, `Relation to Prior Notes`, `Needs Verification`) clauses, canonical 5-module and 3-liaison identities, `0` occurrences of `"summary"` / `"summarize"` / `"summaries"`, and `0` internal PlanPlan or latent jargon leaks across all emitted instructions.
2. **Multi-Basis Pyramid & Trinity Mechanics:** Deterministic unit tests (`test_phase1_trinity_pyramid.py`) verify `Local Up`, `Global Up`, `Global Down`, `Local Down`, and `block_3d`/`directed_3d` KV transport with ResNet `z=0` skip, `ChronologyInertGate` ($g=0.0$), and `M2` `local_depth=0` liaison routing.
3. **Rules-vs-Verbatim-Data Isolation:** Inline JSON/JSONL/CSV/worked-example blocks and external data paths are cleanly isolated into `@rcg/input_analysis/data/<name>` without corrupting prose sections or losing verbatim rows.
4. **Raw Intermediate-Artifact Inspection Gate (`M1` & `M2`):** On every live run, directly inspect `stage_01_m1_overview.json` and `stages/stage_02_m2.json` to confirm: (a) `0` harness metadata keys polluted the glossary, (b) `0` multi-line colon-heading definitions were truncated at a trailing colon, (c) every registered `M1` glossary term carries a live `RCG 2` latent handle (`latent_ids > 0`), and (d) extracted concepts cover every specification section faithfully without task leaks.
