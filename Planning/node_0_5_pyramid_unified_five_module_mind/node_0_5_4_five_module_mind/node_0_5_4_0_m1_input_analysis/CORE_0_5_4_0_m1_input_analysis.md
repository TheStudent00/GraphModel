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
      designation: code (class)
      has_core: false
    - name: isolate_rules_vs_verbatim_data
      designation: code (method)
      has_core: false
    - name: ingest_outer_door_input
      designation: code (method)
      has_core: false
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

- M1InputAnalysisModule — code (class) *(has_core: false)*
- isolate_rules_vs_verbatim_data — code (method) *(has_core: false)*
- ingest_outer_door_input — code (method) *(has_core: false)*

## definition

`M1` Input Analysis module (`Research/pyramid_graph_model/mind/m1_input_analysis.py`; compat `lossless_trinity_pyramid.py`). Serves as the sole entry outer-door exception where raw external task input enters the mind: isolates rules from verbatim data (`@rcg/input_analysis/data/<name>`), extracts clean concepts and multi-line glossary definitions without harness metadata pollution, encodes live `RCG 2` handles, runs `LosslessTrinity` digestion, and emits strictly an `RCGReferenceEnvelope` (`[0_5_1_0]`) to `M2`.

## m1_trinity_ingestion_contract

1. **Entry Outer-Door Exception & Write-Before-Send:** `M1` ingests raw external task input directly into the Central Active `RCG` Hub (`[0_5_0]`) by registering named specification concepts, behavioral rules, scoped glossary definitions, isolated verbatim data artifacts (`@rcg/input_analysis/data/<name>`), `[0_5_0_3]` certainty scores, live 48-layer `RCG 2` KV handles, and typed `RCGConnector` links (`sub_node_of`, `co_node_of`, `specifies`, `data_for`) in `ActiveRCGCircuit`, then emits strictly an `RCGReferenceEnvelope` of `@rcg/...` references to `M2` — never raw copied prose, fixture payloads, or ad-hoc dicts.
2. **Rules-vs-Verbatim-Data Isolation (`isolate_rules_vs_verbatim_data`):** Deterministically extracts inline structured fixtures (fenced JSON, JSONL, CSV, worked-example tables/blocks, and referenced external data paths) into `@rcg/input_analysis/data/<name>` nodes while keeping prose rules clean for the neural Pyramid, exposing exact raw rows via dereferenced `@rcg/...` handles to zero-LLM `M4` and `M3B`/`M3C`.
3. **Clean Concept & Glossary Extraction:** Extracts overview, required entry points, named specification concepts, and glossary definitions while strictly filtering non-domain harness metadata keys and preserving multi-line colon-heading blocks intact rather than truncating at a trailing colon.
4. **Live `RCG 2` Glossary Encoding & `Trinity` Digestion:** Registers `M1` glossary terms via `TwoRCGBridge.register_glossary_term` (`[0_5_0_0]`) for immediate live `RCG 2` handles, then executes `LosslessTrinity` (`[0_5_2_2]`) over untruncated specification sections with 7-axis certainty annotation.

## co_node_boundaries

- **Upstream Premises:** Raw external task specification (entry outer-door exception) and optional prior `RCG 1`/`RCG 2` state.
- **Co-Nodes:** Populates `[0_5_0]` (`reflective_call_graph`), uses `LosslessTrinity` (`[0_5_2_2]`) + `pyramid` (`[0_5_2_0]`), and emits `RCGReferenceEnvelope` (`[0_5_1]`).
- **Downstream Dependents:** Hands registered `@rcg/...` specification, concept, glossary, and data refs to `m2_operations_coordination` (`[0_5_4_1]`).

## design

```yaml
inline:
  M1InputAnalysisModule:
    designation: code (class)
    description: "Entry outer-door module ingesting raw task specifications into RCG nodes, scoped glossary handles, data artifacts, and typed connectors."
  isolate_rules_vs_verbatim_data:
    designation: code (method)
    description: "Deterministically separates fenced JSON/JSONL/CSV/worked-example tables and data paths into @rcg/input_analysis/data/<name> nodes."
  ingest_outer_door_input:
    designation: code (method)
    description: "Executes Write-Before-Send ingestion into ActiveRCGCircuit and RCG 2 KV memory, emitting strictly an RCGReferenceEnvelope to M2."
```

Phase B target: `Research/pyramid_graph_model/mind/m1_input_analysis.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
