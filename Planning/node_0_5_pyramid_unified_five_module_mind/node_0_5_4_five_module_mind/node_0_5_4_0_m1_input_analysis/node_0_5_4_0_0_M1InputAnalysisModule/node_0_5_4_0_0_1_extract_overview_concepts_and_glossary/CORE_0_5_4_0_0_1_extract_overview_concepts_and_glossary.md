---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.extract_overview_concepts_and_glossary
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: extract_overview_concepts_and_glossary
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_0_m1_input_analysis/node_0_5_4_0_0_M1InputAnalysisModule/node_0_5_4_0_0_1_extract_overview_concepts_and_glossary/CORE_0_5_4_0_0_1_extract_overview_concepts_and_glossary.md
super_node:
    name: M1InputAnalysisModule
    path: ../CORE_0_5_4_0_0_M1InputAnalysisModule.md
sub_nodes: []
---

# CORE 0_5_4_0_0_1 — extract_overview_concepts_and_glossary

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.extract_overview_concepts_and_glossary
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

Deterministic `@staticmethod` (`_extract_overview_and_concepts` in `lossless_trinity_pyramid.py:1293` + Phase B `extract_overview_concepts_and_glossary`) that parses the rule-cleaned task specification into a structured task overview, typed `@rcg/input_analysis/concept/<slug>` specifications, and clean `(term, definition)` glossary pairs while filtering harness metadata keys and keeping multi-line colon-heading definitions intact.

## signature_and_data_shapes

```python
@staticmethod
def extract_overview_concepts_and_glossary(
    task_spec: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Tuple[str, str]]]:
    ...
```

- **Overview Dict:** `{"title": str, "canonical_overview": str, "requirements": List[str], "entrypoints": List[str], "concept_count": int, "data_artifacts": List[Dict[str, Any]], "worked_examples_by_symbol": Dict[str, List[Dict[str, Any]]]}` (compat alias preserves raw `task_spec` text field without condensation wording).
- **Concept Record Shape:** `{"node_id": "@rcg/input_analysis/concept/<slug>", "slug": str, "name": str, "title": str, "designation": "grouping" | "code (class)" | "code (function)" | "co-node", "definition": str, "contract_signature": str, "source_kind": "spec_axiom" | "callable_profile" | "partial_sub_node", "is_spec_locked": bool}`.
- **Glossary Pairs:** `List[Tuple[str, str]]` of deduplicated `(term, multi_line_definition)` entries validated against `_STOP_TOKENS` and harness metadata filters.

## rcg_reads_and_writes

- **Reads:** Pure string analysis over `task_spec` after calling `isolate_rules_vs_verbatim_data(task_spec)` to obtain isolated `data_artifacts` and rule-cleaned lines.
- **Writes (Returned Descriptors -> Hub Commit in `ingest_outer_door_input`):** Produces candidate `@rcg/input_analysis/concept/<slug>` specs and `(term, defn)` tuples destined for `TwoRCGBridge.register_glossary_term(..., scope_node_id="@rcg/global", source_node_id="@rcg/input_analysis")` and `translate_node_to_rcg2`. No direct writes to `TwoRCGBridge` occur inside this static method.

## algorithm_and_branching

1. **Data Isolation & Masking:** Invoke `isolate_rules_vs_verbatim_data(task_spec)` and strip isolated inline data block bodies from `task_spec` via `_FENCED_BLOCK_RE`, yielding `cleaned_spec`; extract `entrypoints = _extract_entrypoints(cleaned_spec)` covering `REQUIRED_SYMBOLS:`, `DEFINE`, `def`/`class`, and file/`@rcg` paths.
2. **Line Classification:** Iterate `cleaned_spec.splitlines()`, matching `_HEADING_RE`, `_NUMBERED_SEC_RE`, `_SYMBOL_DEF_RE`, `_DEFINE_LINE_RE`, `_RULE_LINE_RE`, and `_GLOSSARY_COLON_RE`:
   - Heading / numbered section lines finalize any open `current_heading` via `_finalize_heading` (setting `is_spec_locked=True` when title has `"rule"`/`"contract"` or `_has_spec_grounding(definition)` is `True`) and open a new `grouping` concept.
   - `DEFINE <sym>: <body>` lines create `spec_axiom` concepts (`code (class)` if `"exception"`/`"subclass"`/`"class "` appears, else `code (function)`) and register `(sym, body)` in `glossary_pairs`.
   - `def`/`class` signature lines create `callable_profile` concepts (`is_spec_locked=True`).
   - `Rule:` / `Contract:` / `Invariant:` / `Requirement:` lines emit `co-node` concept records (`is_spec_locked=True`) and append to `requirements`.
3. **Multi-Line Colon-Heading Glossary Preservation & Harness Metadata Filter:**
   - When `_GLOSSARY_COLON_RE` matches `term: defn` (or trailing-colon heading `Term:` followed by indented or bulleted continuation lines), accumulate consecutive continuation lines until the next blank line, markdown heading, or new glossary key so multi-line definitions are NEVER truncated at the trailing colon.
   - Reject `term.lower()` if in `_STOP_TOKENS`, `_SCANNER_STOP_LABELS`, or `_HARNESS_METADATA_KEYS` (`run_id`, `checkpoint`, `timeout`, `seed`, `model_id`, `max_tokens`, `temperature`, `work_dir`, `output_dir`, `log_path`, `timestamp`, `task_id`, `eval_mode`, `batch_size`) and reject non-domain URL/comment prefixes (`http`, `//`).
4. **Title & Fallback Concept Guarantee:** Choose `title` via `_truncate_title(..., 80)` from first markdown heading -> first non-skip objective line -> `entrypoints` -> first non-empty line -> `"Untitled Task Specification"`. If `concepts` is empty, synthesize `primary_task_contract` grounded via `requirements`, `entrypoints`, or `_has_spec_grounding(task_spec)`.

## edge_cases_and_invariants

- **Zero Harness Pollution:** Harness metadata lines (`run_id: abc`, `timeout: 30s`, `checkpoint: step_2`) never enter `glossary_pairs` or `@rcg/glossary`.
- **Intact Multi-Line Glossary Blocks:** A colon-terminated label like `**Validation Rule:**
  - Reject empty tokens
  - Raise ValueError` preserves all continuation bullets inside `defn`.
- **Unique Concept Slugs:** `_unique_slug` guarantees collision-free `@rcg/input_analysis/concept/<slug>` URIs even when headings repeat.

## design

```yaml
decorator: staticmethod
inputs:
  - name: task_spec
    type: str
    description: "Untruncated task specification text whose overview, concepts, and glossary definitions are extracted."
outputs:
  name: extracted_spec_bundle
  type: Tuple[Dict[str, Any], List[Dict[str, Any]], List[Tuple[str, str]]]
  description: "Tuple of (overview_dict, concept_node_dicts, glossary_pairs) clean of inline fixtures and harness metadata."
raises: []
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule.isolate_rules_vs_verbatim_data
    name: isolate_rules_vs_verbatim_data
    contract: "Supplies isolated verbatim data_artifacts and strips fixture payloads before prose line parsing."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: "Consumes returned glossary_pairs via TwoRCGBridge.register_glossary_term."
```

Phase B target: `Research/pyramid_graph_model/mind/m1_input_analysis.py` (`M1InputAnalysisModule.extract_overview_concepts_and_glossary`; compat `_extract_overview_and_concepts`).
