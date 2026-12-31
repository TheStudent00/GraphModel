---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: m1_input_analysis
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_0_m1_input_analysis/CORE_0_5_4_0_m1_input_analysis.md
super_node:
    name: five_module_mind
    path: ../CORE_0_5_4_five_module_mind.md
sub_nodes:
    - name: M1InputAnalysisModule
      path: node_0_5_4_0_0_M1InputAnalysisModule/CORE_0_5_4_0_0_M1InputAnalysisModule.md
    - name: normalize_example_cases
      path: node_0_5_4_0_1_normalize_example_cases/CORE_0_5_4_0_1_normalize_example_cases.md
---

# CORE 0_5_4_0 — m1_input_analysis

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [five_module_mind](../CORE_0_5_4_five_module_mind.md)

## sub_nodes

- [M1InputAnalysisModule](node_0_5_4_0_0_M1InputAnalysisModule/CORE_0_5_4_0_0_M1InputAnalysisModule.md) — Stateful `M1` input-ingestion class (`Research/pyramid_graph_model/lossless_trinity_pyramid.py:1137`) owning a dedicated `LosslessTrinity("input_analysis", section_size=480, local_depth=1, pyramid_basis="2d", recurrent_steps=4)` instance and a deterministic `(model_id, session_epoch, spec_sha, cfg_sha)` replay cache (`_replay_cache`).
- [normalize_example_cases](node_0_5_4_0_1_normalize_example_cases/CORE_0_5_4_0_1_normalize_example_cases.md) — Deterministic zero-LLM parser and normalizer (`_normalize_example_cases` + `_parse_structured_text_cases` in `lossless_trinity_pyramid.py:946-1134`) converting heterogeneous worked-example inputs (JSON objects/arrays, JSONL streams, CSV tables, Python literal expressions, markdown call lines `fn(args) -> expected`, and pipe-delimited markdown tables) into canonical typed per-symbol records `{input_args, input_kwargs, expected, raises_type}` stored under `@rcg/input_analysis/data/<name>`.

## definition

`M1` Input Analysis module (`Research/pyramid_graph_model/mind/m1_input_analysis.py`; compat `lossless_trinity_pyramid.py`). Acts as the exclusive entry outer-door boundary where raw external task specifications enter `FiveModulePyramidMind`, separating clean prose specifications from verbatim fixture data (`@rcg/input_analysis/data/<name>`), filtering harness metadata pollution out of scoped glossary entries, encoding live 48-layer `RCG 2` handles, committing typed `ActiveRCGCircuit` nodes/connectors via Write-Before-Send, and emitting strictly an `RCGReferenceEnvelope` (`[0_5_1_0]`) to `M2`.

## module_architecture_and_outer_door_boundary

1. **Sole Entry Outer-Door Boundary:** Raw task strings cross into `M1InputAnalysisModule.ingest_outer_door_input` (`analyze`) before any internal `RCGReferenceEnvelope` exists. All downstream modules (`M2`..`M5`) consume only registered `@rcg/...` URIs dereferenced in `O(1)` via `TwoRCGBridge.dereference_rcg_refs`.
2. **Deterministic Pre-Pyramid Separation:** `isolate_rules_vs_verbatim_data` and `normalize_example_cases` extract inline fenced data, markdown worked-example tables/lists, and external `.json`/`.jsonl`/`.csv` paths into `@rcg/input_analysis/data/<name>` nodes linked via `data_for` edges while stripping raw fixture blocks from the prose stream digested by `LosslessTrinity`.
3. **Glossary Hygiene & Immediate `RCG 2` Grounding:** `extract_overview_concepts_and_glossary` retains multi-line colon-heading definitions intact and drops harness configuration metadata (`run_id`, `checkpoint`, `timeout`, `seed`, etc.) prior to `TwoRCGBridge.register_glossary_term` encoding.

## co_node_boundaries

- **Upstream Premises:** Unmodified external `task_spec` string plus optional prior `RCG 1`/`RCG 2` handles.
- **Co-Nodes:** Writes to `[0_5_0]` (`reflective_call_graph`), digests sections through `LosslessTrinity` (`[0_5_2_2]`), and validates outbound handoffs via `assert_reference_only_envelope` (`[0_5_1_1]`).
- **Downstream Dependents:** Hands registered `@rcg/input_analysis/*` and `@rcg/glossary/*` references to `m2_operations_coordination` (`[0_5_4_1]`).

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: "Registers M1 concepts, glossary terms, data artifacts, and RCG 2 KV handles before emitting any envelope."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Validates every outbound M1 -> M2 RCGReferenceEnvelope under Write-Before-Send."
sub_nodes:
  - M1InputAnalysisModule
  - normalize_example_cases
```

Phase B target: `Research/pyramid_graph_model/mind/m1_input_analysis.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
