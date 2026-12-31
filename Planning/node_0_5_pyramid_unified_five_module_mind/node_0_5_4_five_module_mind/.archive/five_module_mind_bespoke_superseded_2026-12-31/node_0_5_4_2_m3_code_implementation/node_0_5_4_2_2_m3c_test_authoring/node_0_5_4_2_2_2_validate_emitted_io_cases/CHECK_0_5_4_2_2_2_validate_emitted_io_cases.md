---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.validate_emitted_io_cases.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.validate_emitted_io_cases

1. Verify `validate_emitted_io_cases` salvages truncated trailing items cleanly when earlier `IO_CASES` entries are AST-valid, and flags completely unparseable output with `retry_reason='syntax_or_truncated'`.
2. Verify duplicated `IO_CASES` (`raw_n >= 4` with `uniq_n < 3` or `uniq_n / raw_n < 0.6`) return `valid=False, retry_reason='duplicate_cases'`, while mild duplicates above threshold are deduplicated cleanly.
3. Verify suites referencing `forbidden_symbols`, importing candidate modules, or dropping expected compound spec tokens fail validation deterministically.
