---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.isolate_rules_vs_verbatim_data
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: isolate_rules_vs_verbatim_data
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_0_m1_input_analysis/node_0_5_4_0_0_M1InputAnalysisModule/node_0_5_4_0_0_0_isolate_rules_vs_verbatim_data/CORE_0_5_4_0_0_0_isolate_rules_vs_verbatim_data.md
super_node:
    name: M1InputAnalysisModule
    path: ../CORE_0_5_4_0_0_M1InputAnalysisModule.md
sub_nodes: []
---

# CORE 0_5_4_0_0_0 — isolate_rules_vs_verbatim_data

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.isolate_rules_vs_verbatim_data
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M1InputAnalysisModule](../CORE_0_5_4_0_0_M1InputAnalysisModule.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministic `@staticmethod` (`_extract_verbatim_data_artifacts` in `lossless_trinity_pyramid.py:1156` + Phase B `isolate_rules_vs_verbatim_data`) that scans an untruncated external `task_spec`, separates verbatim structured fixture blocks, worked-example tables/sections, and referenced `.json`/`.jsonl`/`.csv` paths into `@rcg/input_analysis/data/<name>` artifact records, and produces a clean rule-only specification stream for `LosslessTrinity` digestion.

## signature_and_data_shapes

```python
@staticmethod
def isolate_rules_vs_verbatim_data(
    task_spec: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], str]:
    ...
```

- **Compat Alias (`_extract_verbatim_data_artifacts`):** Returns `(artifacts, worked_examples_by_symbol)` (`Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]`); Phase B exposes `(artifacts, worked_examples_by_symbol, cleaned_rules_text)`.
- **Artifact Dict Shape:** `{"node_id": "@rcg/input_analysis/data/<slug>", "name": str, "kind": "inline_data" | "external_file", "format": "json" | "jsonl" | "csv" | "python" | "markdown_examples" | "markdown_table", "description": str, "file_path": Optional[str], "raw_text": str, "row_count": int, "worked_examples_by_symbol": Dict[str, List[Dict[str, Any]]], "target_symbols": List[str]}`.
- **Aggregated Per-Symbol Case Map:** `Dict[str, List[Dict[str, Any]]]` mapping each function/class symbol to deduplicated normalized case records produced by `normalize_example_cases`.

## rcg_reads_and_writes

- **Reads:** Pure string scan of `task_spec` plus bounded `Path(fp).read_text(...)` (`<= 524,288` bytes) for referenced external `.json`/`.jsonl`/`.csv` files when `Path(fp).is_file()` holds.
- **Writes (Returned Descriptor -> Hub Commit in `ingest_outer_door_input`):** Allocates deterministic `@rcg/input_analysis/data/<slug>` URIs (unique collision-suffixed slugs via `_slugify_concept(..., fallback="data_artifact")`) and declares `data_for` `RCGConnector` bindings from `@rcg/input_analysis/data/<slug>` to each implicated `@rcg/input_analysis/concept/<sym>` and `@rcg/input_analysis/overview`. Zero direct mutation of `ActiveRCGCircuit` inside this pure extractor.

## algorithm_and_branching

1. **Inline Fenced Block Scan (`_FENCED_BLOCK_RE`):** Iterate every fenced code block; record `(m.start(), m.end())` in `fenced_spans`. When tag is in `("json", "jsonl", "examples", "data", "csv", "python", "")`, dispatch `body` to `normalize_example_cases` / `_parse_structured_text_cases(body, tag or "python")`. If `ok` holds (and for untagged/`python` blocks `sym_map` is non-empty so executable spec pseudocode is never misclassified as fixture data), allocate `inline_<fmt>_<idx>` and append an `inline_data` artifact.
2. **Masked Worked-Examples & Markdown-Table Scan:** Replace characters inside `fenced_spans` with spaces (preserving newlines) so fenced code is never double-parsed. Scan lines matching `_EXAMPLES_HDR_RE` (`Worked Examples:` / `## Examples`) until the next `_HEADING_RE` or non-example prose paragraph; also detect GitHub-flavored markdown tables (`| fn | args | expected |` with separator row `| --- | ... |`) outside fences. Parse via `_parse_structured_text_cases(..., "markdown_examples")` or table parser; on hit, emit `worked_examples_<k>` artifact.
3. **External Data File Reference Scan (`_EXT_DATA_FILE_RE`):** Deduplicate matched `.json`/`.jsonl`/`.csv` paths; if readable on disk (`is_file()`), read up to `524288` bytes and parse rows according to extension; if unreadable/missing, still emit an `external_file` artifact tagged `"referenced path"` so `M3B`/`M4` know the path exists in the spec.
4. **Rule-Stream Cleaning (`cleaned_rules_text`):** Strip isolated inline data blocks (retaining a compact `[DATA_REF: @rcg/input_analysis/data/<slug>]` placeholder or empty replacement matching `_extract_overview_and_concepts` masking) so `LosslessTrinity` never wastes section budget encoding raw JSON/CSV rows, while retaining verbatim `raw_text` (`<= 2000` preview chars in metadata plus full parsed `worked_examples_by_symbol`) for `M4`/`M3C` dereferencing.
5. **Deduplicated Merging:** Hash each normalized case via `json.dumps(c, sort_keys=True, default=str)` per symbol so identical cases appearing in both an inline table and a JSON block appear once.

## edge_cases_and_invariants

- **Executable Code Protection:** Untagged or ` ```python ``` ` fenced blocks containing `def`/`class` specifications (`not sym_map`) are skipped as specification code, never stripped as data.
- **Unreadable External Paths:** `OSError` when probing external paths never raises; `readable=False`, `row_count=0`, and the path stays registered as an `external_file` node.
- **Slug Uniqueness:** Repeated labels (`inline_json_1`, `file_cases`) receive monotonic `_2`, `_3` suffixes guaranteeing unique `@rcg/input_analysis/data/<slug>` URIs.

## design

```yaml
decorator: staticmethod
inputs:
  - name: task_spec
    type: str
    description: "Full untruncated external task specification text entering M1."
outputs:
  name: isolated_data_bundle
  type: Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], str]
  description: "Tuple of (data_artifacts, worked_examples_by_symbol, cleaned_rules_text) preserving verbatim fixtures separately from prose rules."
raises: []
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.normalize_example_cases
    name: normalize_example_cases
    contract: "Normalizes extracted JSON/JSONL/CSV/table payloads into canonical per-symbol case dicts."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.ingest_outer_door_input
    name: ingest_outer_door_input
    contract: "Persists returned @rcg/input_analysis/data/<slug> records and data_for connectors via TwoRCGBridge before M2 handoff."
```

Phase B target: `Research/pyramid_graph_model/mind/m1_input_analysis.py` (`M1InputAnalysisModule.isolate_rules_vs_verbatim_data`; compat `_extract_verbatim_data_artifacts`).
