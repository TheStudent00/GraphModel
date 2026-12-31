---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.validate_emitted_io_cases
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: validate_emitted_io_cases
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_2_m3c_test_authoring/node_0_5_4_2_2_2_validate_emitted_io_cases/CORE_0_5_4_2_2_2_validate_emitted_io_cases.md
super_node:
    name: m3c_test_authoring
    path: ../CORE_0_5_4_2_2_m3c_test_authoring.md
sub_nodes: []
---

# CORE 0_5_4_2_2_2 — validate_emitted_io_cases

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.validate_emitted_io_cases
- **level:** 5
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3c_test_authoring](../CORE_0_5_4_2_2_m3c_test_authoring.md)

## sub_nodes

*(none — leaf node)*

## definition

Validates synthesized `M3C` `IO_CASES` and `def test_*():` suites for AST/syntactic soundness, truncated-block salvageability, non-duplication diversity (`uniq_n / raw_n >= 0.6`), boundary and exception-class coverage, forbidden-symbol isolation, and exact specification token, identifier, and grammar fidelity.

## signature_and_data_shapes

```python
def validate_emitted_io_cases(
    raw_text: str,
    *,
    target_name: str,
    expected_tokens: Sequence[str] = (),
    expected_exceptions: Sequence[str] = (),
    forbidden_symbols: Sequence[str] = (),
    min_unique_ratio: float = 0.6,
) -> Dict[str, Any]: ...
```

- **Return Dict Schema:**
  - `valid` (`bool`): `True` only when AST parsing succeeds, diversity thresholds pass, forbidden symbols are absent, and target/spec checks hold.
  - `cleaned_code` (`str`): Deduplicated, AST-valid Python test module (empty string on hard failure).
  - `retry_reason` (`str`): `""` on pass, `"duplicate_cases"` when diversity fails (`_RETRY_DUPLICATE_NOTE`), `"syntax_or_truncated"` on parse failure (`_RETRY_SYNTAX_NOTE`), or `"spec_or_forbidden_violation"` when target/forbidden/exception checks fail.
  - `raw_count` / `unique_count` (`int`): Counts returned by `_io_cases_diversity_stats`.

## rcg_reads_and_writes

- **Reads:** Inspects raw generated text from `backend.generate` along with target name, specification exception/token expectations, and forbidden symbol names dereferenced from `[0_5_0]`.
- **Writes:** Pure in-memory validator with zero mutations to `[0_5_0]` or disk; upstream `author_node_io_cases` writes passing `cleaned_code` into `@rcg/tests/<node_slug>` only after `valid == True`.

## algorithm_and_branching

1. Extract fenced Python via `_extract_fenced_python(raw_text)` and strip candidate imports or prose artifacts via `_clean_synthesized_test_code`.
2. Check `_is_valid_test_suite_ast(cand)`: if invalid, attempt recovery with `_salvage_truncated_test_suite(cand)` and re-check `_is_valid_test_suite_ast`; if still invalid, return `valid=False, retry_reason="syntax_or_truncated"`.
3. Inspect AST calls and `IO_CASES` `fn` entries: reject suites that import/call any symbol in `forbidden_symbols` or fail to target `target_name` directly.
4. Measure diversity via `_io_cases_diversity_stats(valid_code)` -> `(raw_n, uniq_n, has_other)`: if `raw_n >= 4` and `not has_other` and (`uniq_n < 3` or `(uniq_n / raw_n) < min_unique_ratio`), return `valid=False, retry_reason="duplicate_cases"` so the caller retries with `_RETRY_DUPLICATE_NOTE`.
5. Verify any non-empty `expected_exceptions` names appear in `expected_exc` or `pytest.raises` / `try..except` checks when boundary/error rules are required, and confirm `expected_tokens` are preserved verbatim without silent character truncation.
6. If `raw_n > uniq_n`, run `_deduplicate_io_cases_code(valid_code)` and return `valid=True` with normalized `cleaned_code`.

## edge_cases_and_invariants

- **No Solution Imports:** Rejects any emitted suite containing `import` statements targeting the candidate module or solution symbol directly, since candidate globals are injected by `M4`'s sandbox.
- **Truncated Salvage Bound:** `_salvage_truncated_test_suite` only keeps complete AST-valid `IO_CASES` dicts and complete `def test_*():` blocks; partial trailing expressions are always discarded cleanly.
- **Exact Token Fidelity:** Compound identifiers, dotted attributes, and multi-character operators specified in `expected_tokens` must remain intact inside test inputs rather than being split or dropped.

## design

```yaml
inputs:
  - name: raw_text
    type: str
    description: "Raw LLM response text containing fenced Python IO_CASES and/or test_* functions."
  - name: target_name
    type: str
    description: "Exact callable symbol name that every emitted test case must exercise."
  - name: expected_tokens
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Specification lexical tokens/identifiers that must remain intact in test cases."
  - name: expected_exceptions
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Exception class names required when specification error paths are under test."
  - name: forbidden_symbols
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Later-stage symbols prohibited from appearing in emitted tests."
  - name: min_unique_ratio
    type: float
    default: "0.6"
    kw_only: true
    description: "Minimum unique-to-raw IO_CASES ratio before triggering duplicate-case retry."
outputs:
  name: validation_report
  type: Dict[str, Any]
  description: "Structured validation outcome with valid flag, cleaned_code, retry_reason, and diversity counts."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner
    name: code_runner
    contract: "Executes validated IO_CASES and test_* functions inside isolated M4 subprocesses."
    description: "Consumes validated cleaned_code produced here."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3c_test_authoring.py` (`validate_emitted_io_cases`; compat `_emit_single_slice` + `general_lab_verifier` AST helpers).
