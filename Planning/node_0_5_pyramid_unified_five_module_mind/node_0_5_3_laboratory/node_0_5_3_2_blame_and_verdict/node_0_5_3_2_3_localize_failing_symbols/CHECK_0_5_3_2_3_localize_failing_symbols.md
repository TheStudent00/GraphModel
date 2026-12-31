---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.localize_failing_symbols.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.localize_failing_symbols

1. Verify Tier 1 prioritizes non-exception symbols sharing `len >= 4` tokens with `FAIL t<NN>_<slug>:` lines ahead of downstream traceback-only symbols.
2. Verify Tier 2 extracts frames from both `-> in <fn> line N` and `File "...", line N, in <fn>` while excluding `t<NN>_*` test functions.
3. Verify Tiers 3, 4, and 5 rank word-boundary report mentions, worked-example symbols, and remaining non-exception candidates in strict order while excluding all exception classes.
4. Verify verified-node shielding blocks selection of any node with `prior.passed is True` and (`certainty_u >= 0.99` or neither `in <sym>` nor `<sym>(` present in `raw_report`), returning `None` when all candidates are shielded.
5. Verify `SyntaxError` in `code` degrades gracefully using `candidate_symbols` and naming heuristics with `m4_llm_calls == 0`.
