---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: M1InputAnalysisModule
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_0_m1_input_analysis/node_0_5_4_0_0_M1InputAnalysisModule/CORE_0_5_4_0_0_M1InputAnalysisModule.md
super_node:
    name: m1_input_analysis
    path: ../CORE_0_5_4_0_m1_input_analysis.md
sub_nodes:
    - name: isolate_rules_vs_verbatim_data
      path: node_0_5_4_0_0_0_isolate_rules_vs_verbatim_data/CORE_0_5_4_0_0_0_isolate_rules_vs_verbatim_data.md
    - name: extract_overview_concepts_and_glossary
      path: node_0_5_4_0_0_1_extract_overview_concepts_and_glossary/CORE_0_5_4_0_0_1_extract_overview_concepts_and_glossary.md
    - name: ingest_outer_door_input
      path: node_0_5_4_0_0_2_ingest_outer_door_input/CORE_0_5_4_0_0_2_ingest_outer_door_input.md
---

# CORE 0_5_4_0_0 — M1InputAnalysisModule

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis.M1InputAnalysisModule
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m1_input_analysis](../CORE_0_5_4_0_m1_input_analysis.md)

## sub_nodes

- [isolate_rules_vs_verbatim_data](node_0_5_4_0_0_0_isolate_rules_vs_verbatim_data/CORE_0_5_4_0_0_0_isolate_rules_vs_verbatim_data.md) — Deterministic `@staticmethod` (`_extract_verbatim_data_artifacts` in `lossless_trinity_pyramid.py:1156` + Phase B `isolate_rules_vs_verbatim_data`) that scans an untruncated external `task_spec`, separates verbatim structured fixture blocks, worked-example tables/sections, and referenced `.json`/`.jsonl`/`.csv` paths into `@rcg/input_analysis/data/<name>` artifact records, and produces a clean rule-only specification stream for `LosslessTrinity` digestion.
- [extract_overview_concepts_and_glossary](node_0_5_4_0_0_1_extract_overview_concepts_and_glossary/CORE_0_5_4_0_0_1_extract_overview_concepts_and_glossary.md) — Deterministic `@staticmethod` (`_extract_overview_and_concepts` in `lossless_trinity_pyramid.py:1293` + Phase B `extract_overview_concepts_and_glossary`) that parses the rule-cleaned task specification into a structured task overview, typed `@rcg/input_analysis/concept/<slug>` specifications, and clean `(term, definition)` glossary pairs while filtering harness metadata keys and keeping multi-line colon-heading definitions intact.
- [ingest_outer_door_input](node_0_5_4_0_0_2_ingest_outer_door_input/CORE_0_5_4_0_0_2_ingest_outer_door_input.md) — Entry outer-door method (`analyze` in `lossless_trinity_pyramid.py:1476` + Phase B `ingest_outer_door_input`) that ingests an untruncated external `task_spec`, runs verbatim data isolation and concept/glossary extraction, encodes immediate live `RCG 2` glossary handles via `TwoRCGBridge.register_glossary_term`, executes `LosslessTrinity` digestion with 7-axis certainty annotation, commits all nodes and typed connectors (`sub_node_of`, `co_node_of`, `specifies`, `data_for`) into `ActiveRCGCircuit` (`Write-Before-Send`), and emits strictly a validated `RCGReferenceEnvelope` to `M2`.

## definition

Stateful `M1` input-ingestion class (`Research/pyramid_graph_model/lossless_trinity_pyramid.py:1137`) owning a dedicated `LosslessTrinity("input_analysis", section_size=480, local_depth=1, pyramid_basis="2d", recurrent_steps=4)` instance and a deterministic `(model_id, session_epoch, spec_sha, cfg_sha)` replay cache (`_replay_cache`). Coordinates deterministic pre-pyramid extraction, immediate `RCG 2` glossary encoding, 7-axis certainty scoring, `ActiveRCGCircuit` persistence, and strict reference-only handoff to `M2`.

## state_and_lifecycle

1. **`self.trinity`:** `LosslessTrinity` (`[0_5_2_2]`) configured for `"input_analysis"` with `section_size: int = 480`, `local_depth: int = 1`, `pyramid_basis: str = "2d"`, and `recurrent_steps: int = 4`, splitting untruncated task specifications on half-lapped line boundaries without truncating trailing sections.
2. **`self._replay_cache`:** In-memory dictionary keyed by `(bridge.model_id, bridge.session_epoch, spec_sha, cfg_sha)` verifying live `apex_handle.latent_id` presence in `backend.local_handles` or `backend.latent_store` before returning zero-call replay hits.
3. **Method Pipeline:** Invokes `isolate_rules_vs_verbatim_data` -> `extract_overview_concepts_and_glossary` -> `ingest_outer_door_input` while keeping external raw text strictly confined to `M1`'s outer door.

## design

```yaml
bases: []
inputs:
  - name: section_size
    type: int
    default: "480"
    description: "Character window passed to LosslessTrinity for half-lapped specification slicing."
  - name: local_depth
    type: int
    default: "1"
    description: "Local pyramid recursion depth used by the ServiceCore inside input_analysis."
  - name: pyramid_basis
    type: str
    default: "'2d'"
    description: "Multi-basis projection mode for LosslessTrinity cores."
  - name: recurrent_steps
    type: int
    default: "4"
    description: "Recurrent refinement passes executed across Trinity latent encodings."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity
    name: trinity
    contract: "Supplies LosslessTrinity('input_analysis') StateCore/ContextCore/ServiceCore digestion."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Receives M1 Write-Before-Send nodes and typed connectors before M2 handoff."
sub_nodes:
  - isolate_rules_vs_verbatim_data
  - extract_overview_concepts_and_glossary
  - ingest_outer_door_input
```

Phase B target: `Research/pyramid_graph_model/mind/m1_input_analysis.py` (`M1InputAnalysisModule`).
