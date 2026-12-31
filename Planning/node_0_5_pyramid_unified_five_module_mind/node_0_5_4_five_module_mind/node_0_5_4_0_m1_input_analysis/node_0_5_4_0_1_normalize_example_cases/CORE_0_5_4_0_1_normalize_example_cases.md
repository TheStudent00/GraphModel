---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.normalize_example_cases
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: normalize_example_cases
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_0_m1_input_analysis/node_0_5_4_0_1_normalize_example_cases/CORE_0_5_4_0_1_normalize_example_cases.md
super_node:
    name: m1_input_analysis
    path: ../CORE_0_5_4_0_m1_input_analysis.md
sub_nodes: []
---

# CORE 0_5_4_0_1 — normalize_example_cases

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.normalize_example_cases
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m1_input_analysis](../CORE_0_5_4_0_m1_input_analysis.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministic zero-LLM parser and normalizer (`_normalize_example_cases` + `_parse_structured_text_cases` in `lossless_trinity_pyramid.py:946-1134`) converting heterogeneous worked-example inputs (JSON objects/arrays, JSONL streams, CSV tables, Python literal expressions, markdown call lines `fn(args) -> expected`, and pipe-delimited markdown tables) into canonical typed per-symbol records `{input_args, input_kwargs, expected, raises_type}` stored under `@rcg/input_analysis/data/<name>`.

## signature_and_data_shapes

```python
def normalize_example_cases(
    parsed_or_raw: Any,
    fmt: str = "auto",
    default_sym: str = "",
) -> Tuple[Dict[str, List[Dict[str, Any]]], int, bool]:
    ...
```

- **Compat Functions:** Preserves `_normalize_example_cases(parsed: Any, default_sym: str = "") -> Tuple[Dict[str, List[Dict[str, Any]]], int]` and `_parse_structured_text_cases(raw_text: str, fmt: str) -> Tuple[Dict[str, List[Dict[str, Any]]], int, bool]`.
- **Canonical Normalized Case Record:** `{"fn": str, "input_args": List[Any], "input_kwargs": Dict[str, Any], "expected": Any, "raises_type": Optional[str]}` (while emitting/accepting compat keys `args`, `kwargs`, `expected_exc` for existing `GeneralLabVerifier` / `IO_CASES` consumers).

## rcg_reads_and_writes

- **Reads:** Pure in-memory transformation over parsed Python structures or raw UTF-8 fixture text (`json`, `jsonl`, `csv`, `python`, `markdown_examples`, `markdown_table`).
- **Writes (Indirect via `M1InputAnalysisModule`):** Supplies normalized `worked_examples_by_symbol` payloads persisted inside `@rcg/input_analysis/data/<slug>` nodes and `data_artifacts/*.json` archives by `TwoRCGBridge.register_data_artifact`. Zero direct side effects or disk I/O.

## algorithm_and_branching

1. **Dispatch by Format (`_parse_structured_text_cases`):**
   - If `parsed_or_raw` is already a `dict` or `list` (and `fmt == "auto"`), delegate directly to `_normalize_example_cases(parsed_or_raw, default_sym=default_sym)`.
   - **`csv`:** Read via `csv.DictReader(io.StringIO(txt))`; decode JSON-like cell values starting with `[`/`{` or `true`/`false`/`null`, coerce numeric `expected`/`output` strings matching `^-?\d+(?:\.\d+)?$` to `int`/`float`, and normalize rows.
   - **`json` / `jsonl` / `data` / `examples`:** For non-`jsonl`, attempt `json.loads` then `ast.literal_eval`; if `dict`/`list`, normalize and return. Otherwise iterate non-empty lines with `json.loads`; if all lines decode cleanly, normalize `jl_rows`.
   - **`python`:** Parse via `ast.parse(txt)` requiring single `ast.Expr` or `ast.Assign` and evaluate safely via `ast.literal_eval` (zero `eval`/`exec`).
   - **`markdown_examples` / `markdown_table`:** Parse JSON-object lines, `_CALL_EXAMPLE_RE` lines (`fn(a, b=1) -> out` or `raises ExcType`) via `ast.parse(f"_f({arg_src})", mode="eval")` + `ast.literal_eval`, and pipe-delimited markdown table rows (`| fn | input_args | input_kwargs | expected | raises_type |`) skipping divider rows (`| --- |`).
2. **Shape Extraction (`_normalize_example_cases`):**
   - Accept single-case dicts (`fn`/`fn_name`/`symbol`/`function`), envelope dicts (`examples`/`cases`/`rows` list), symbol-keyed dicts (`{sym: [case, ...]}`), or flat lists of dicts.
   - Extract `input_args` / `input_kwargs` from `input_args`/`args`, `inputs`/`input` (list -> positional, dict -> kwargs, scalar -> single-element list), or `kwargs`-only dicts.
   - Extract outcome from `raises_type` / `expected_exc`, `{"__type__": "exception", "exc_type": ...}` inside `expected`/`output`, or value `expected`/`output`. Skip incomplete rows lacking both callable symbol and expected outcome.

## edge_cases_and_invariants

- **Safe Literal Evaluation Only:** Arbitrary code expressions in `python` or `markdown_examples` blocks fail `ast.literal_eval` silently and return `({}, 0, False)` rather than executing untrusted code.
- **Exception Representation Parity:** Both `raises_type: "ValueError"` and `expected: {"__type__": "exception", "exc_type": "ValueError"}` normalize uniformly without losing exception class identity.
- **Empty/Whitespace Input:** Returns `({}, 0, False)` deterministically with zero exceptions.

## design

```yaml
inputs:
  - name: parsed_or_raw
    type: Any
    description: "Structured dict/list or raw fixture text in json/jsonl/csv/python/markdown format."
  - name: fmt
    type: str
    default: "'auto'"
    description: "Explicit format selector ('auto', 'json', 'jsonl', 'csv', 'python', 'markdown_examples', 'markdown_table')."
  - name: default_sym
    type: str
    default: "''"
    description: "Fallback symbol name when individual case objects omit fn/symbol keys."
outputs:
  name: normalized_cases
  type: Tuple[Dict[str, List[Dict[str, Any]]], int, bool]
  description: "Tuple of (by_symbol_cases, row_count, parse_ok) with typed {input_args, input_kwargs, expected, raises_type} records."
raises: []
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.isolate_rules_vs_verbatim_data
    name: isolate_rules_vs_verbatim_data
    contract: "Invokes normalize_example_cases on isolated inline blocks, markdown tables, and external files."
```

Phase B target: `Research/pyramid_graph_model/mind/m1_input_analysis.py` (`normalize_example_cases`; compat `_normalize_example_cases` + `_parse_structured_text_cases`).
