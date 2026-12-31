---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.annotate_slot_certainty_directive
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: annotate_slot_certainty_directive
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_11_annotate_slot_certainty_directive/CORE_0_5_0_3_11_annotate_slot_certainty_directive.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_11 — annotate_slot_certainty_directive

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.annotate_slot_certainty_directive
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [certainty](../CORE_0_5_0_3_certainty.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministic statement framing and idempotent context-slot annotation helper group uniting `plain_english_reliability_label`, `format_certainty_structured_header` (Python telemetry `[CERTAINTY | ...]`), `format_certainty_annotated_statement` (plain-English LLM header `[<label>]`), `strip_certainty_header`, and `infer_and_annotate_context_item`.

## rcg_reads_and_writes

- **Reads:** Raw `Reflective Call Graph`, `M4` Laboratory, `M3A`, or `co-node` contract strings (including embedded JSON metrics `pool_passed`, `pool_total`, `n_probes`, `boundary_categories`, `verified_commit_sha`, `source_node_id`, `upstream_contract_changed`), `ActiveRCGCircuit`, `active_contract_text`, and `current_commit_sha`.
- **Writes:** Returns `(annotated_text, MultiAxisInputCertainty)` consumed by `TwoRCGBridge.annotate_rcg_statement`, `M3BTodoDepthPyramid.build_candidate_context_sections`, and `PerNodeLabVerifier` evidence ordering; verifies lexical purity via `rcg_ee.assert_lexical_purity`.

## algorithm_and_branching

1. **Idempotency Check (`infer_and_annotate_context_item`):** Attempt `_parse_existing_header(raw_item, focal_node_id)`; if matched, return `(str(raw_item), existing)` immediately without re-wrapping.
2. **Header Stripping (`strip_certainty_header`):** Loop stripping leading `_CERTAINTY_HEADER_RE`, `_LEGACY_CERTAINTY_HEADER_RE`, and `_PLAIN_ENGLISH_HEADER_RE` matches cleanly.
3. **Metric & Source-Kind Inference:** Extract JSON metrics via `_extract_embedded_json_metrics(body)` or `passed/total` regex and `commit_sha=...`; classify `source_kind` across prefixes (`ConcreteLabAssertionFailure`/`FailureWitness` -> `lab_counterexample`, `SolverRefutation`/`TrimmedTree` -> `solver_refutation`, `NegativeConstraint` -> `lab_counterexample` / `m3a_diagnosis` / `negative_constraint`, `M3ADiagnosis` -> `m3a_diagnosis`, `CallableProfile` -> `callable_profile`, `PartialSubNode` -> `partial_sub_node`, `co_node_stub`/`related_signature`/`co_node_contract`/`related_contract` -> `conode_contract`, `stdlib_fact`, `SPEC_AXIOM`/`amplified_spec`/`signature:`).
4. **Evaluate & Label:** Call `evaluate_multi_axis_input_certainty(...)`, map to one of the 9 canonical labels in `plain_english_reliability_label(cert)`, assert lexical purity via `rcg_ee.assert_lexical_purity`, and return `(format_certainty_annotated_statement(body, cert), cert)`.

## edge_cases_and_invariants

- **Zero Double-Wrapping:** Calling `infer_and_annotate_context_item` or `format_certainty_annotated_statement` repeatedly on an already-annotated string is strictly idempotent (`ann2 == ann1`, `strip_certainty_header(ann1) == raw`).
- **No Telemetry Leakage into LLM Prompts:** `format_certainty_annotated_statement` emits only the plain-English `[<label>]` header (never `[CERTAINTY | DIRECT=...]` machine telemetry); `format_certainty_structured_header` is reserved strictly for Python-only telemetry.
- **Malformed Embedded JSON Tolerance:** `_extract_embedded_json_metrics` catches JSON parse errors and falls back to `passed/total` ratio regex.

## design

```yaml
decorator: null
inputs:
  - name: raw_item
    type: str
  - name: focal_node_id
    type: str
  - name: circuit
    type: Optional[ActiveRCGCircuit]
    default: null
  - name: default_source_kind
    type: Optional[str]
    default: null
  - name: active_contract_text
    type: str
    default: ""
  - name: current_commit_sha
    type: str
    default: ""
outputs:
  - name: annotated_statement
    type: str
  - name: certainty
    type: MultiAxisInputCertainty
raises:
  - type: ValueError
    description: rcg_ee.assert_lexical_purity detects a forbidden socio-familial or mortal-lifecycle term in the emitted label
co_nodes:
  - evaluate_multi_axis_input_certainty
  - MultiAxisInputCertainty
sub_nodes: []
```

**Python Signatures:**
```python
def strip_certainty_header(text: str) -> str:
def plain_english_reliability_label(cert: MultiAxisInputCertainty) -> str:
def format_certainty_structured_header(cert: MultiAxisInputCertainty) -> str:
def format_certainty_annotated_statement(raw_statement: str, cert: MultiAxisInputCertainty) -> str:
def infer_and_annotate_context_item(
    raw_item: str,
    *,
    focal_node_id: str,
    circuit: Optional[ActiveRCGCircuit] = None,
    default_source_kind: Optional[str] = None,
    active_contract_text: str = "",
    current_commit_sha: str = "",
) -> Tuple[str, MultiAxisInputCertainty]:
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
