---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: node
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/CORE_0_5_0_0_node.md
super_node:
    name: reflective_call_graph
    path: ../CORE_0_5_0_reflective_call_graph.md
sub_nodes:
    - name: PlanPlanNodeSpec
      path: node_0_5_0_0_0_PlanPlanNodeSpec/CORE_0_5_0_0_0_PlanPlanNodeSpec.md
    - name: TwoRCGBridge
      path: node_0_5_0_0_1_TwoRCGBridge/CORE_0_5_0_0_1_TwoRCGBridge.md
    - name: _strip_prior_notes_header
      path: node_0_5_0_0_2__strip_prior_notes_header/CORE_0_5_0_0_2__strip_prior_notes_header.md
---

# CORE 0_5_0_0 — node

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reflective_call_graph](../CORE_0_5_0_reflective_call_graph.md)

## sub_nodes

- [PlanPlanNodeSpec](node_0_5_0_0_0_PlanPlanNodeSpec/CORE_0_5_0_0_0_PlanPlanNodeSpec.md) — Model-agnostic `@dataclass` representing a single `PlanPlan` node record persisted in `RCG 1` and translated into `RCG 2`.
- [TwoRCGBridge](node_0_5_0_0_1_TwoRCGBridge/CORE_0_5_0_0_1_TwoRCGBridge.md) — Central bridge class synchronizing permanent git-backed `RCG 1` `PlanPlan` archives and live 48-layer `RCG 2` `TwoTierLatentVault` KV graphs.
- [_strip_prior_notes_header](node_0_5_0_0_2__strip_prior_notes_header/CORE_0_5_0_0_2__strip_prior_notes_header.md) — Deterministic idempotency helper that strips any leading or embedded `--- PRIOR NOTES & DEFINITIONS ---` or `Prior Notes & Definitions:` block from prompt text before regex glossary extraction so the front-door scanner never re-ingests its own previously prepended output.

## definition

Central `PlanPlanNodeSpec`, `TwoRCGBridge`, `O(1)` reference dereferencer, and universal `<1 ms` front-door context scanner module (`Research/pyramid_graph_model/rcg/node.py`; compat `Research/pyramid_graph_model/two_rcg_bridge.py`). Couples `RCG 1` (permanent model-agnostic git-backed `PlanPlan` archive plus `.rcg1_<subdir>_sidecar.json` and `data_artifacts/*.json`) with `RCG 2` (live 48-layer KV cache in `TwoTierLatentVault`), surfaces propagated `ActiveRCGCircuit.received_context` (`[0_5_0_2]`) via `O(1)` `dereference_rcg_refs`, and executes zero-LLM glossary ingestion, `G3` scoped override isolation, deduplicated latent handle caching, and canonical `E4b` prior-note rendering at module front doors.

## rcg_reads_and_writes

- **Reads:** `RCG 1` `CORE_*.md` trees and `.rcg1_<plan_subdir>_sidecar.json`, `TwoTierLatentVault` (`headers.json`, `content_cache.json`, `stack_entries.jsonl`), `ActiveRCGCircuit.headers`/`received_context`, `RCGConnectorRegistry`, `RCGEpistemicEngine`, and incoming `RCGReferenceEnvelope` packets.
- **Writes:** Folder-backed `RCG 1` `CORE`/`CHECK`/`PROGRESS`/`DASHBOARD.md` trees + sidecars + `data_artifacts/<slug>.json`, `RCG 2` 48-layer KV handles (`rcg2_project`), `_scoped_glossary` + `_glossary_latent_cache` (`@rcg/global` vs. `G3`-isolated scope nodes), typed `RCGConnector` bindings, `@rcg/self/mind/*` organ nodes, and `.mindseye/meta_runs.jsonl`.

## algorithm_and_branching

1. **Model-Agnostic Persistence (`PlanPlanNodeSpec` + `write_rcg1_planplan_tree` / `load_rcg1_planplan_tree`):** Enforces `has_core=True` under the Phase B folder-backed ban, validates lexical purity via `_check_spec_purity`, writes deterministic `CORE`/`CHECK`/`PROGRESS` folders + sidecar + git commit, and reloads cleanly without PyYAML.
2. **Two-Tier `RCG 2` Projection & `O(1)` Dereferencing (`rcg2_project`, `dereference_rcg_refs`):** Projects `RCG 1` specs into live 48-layer KV handles via `V6` technical-brief abstraction (`0` `'Summarize'`/`'Summary'` tokens) and resolves `RCGReferenceEnvelope` `@rcg/...` URIs in `O(1)` in memory (`0` GPU encodes).
3. **Universal `<1 ms` Front-Door Enrichment (`_strip_prior_notes_header`, `extract_and_register_glossary_definitions`, `register_glossary_term`, `register_data_artifact`, `scan_input_glossary_and_rcg_matches`, `attach_core_front_door_context`):** Strips prior headers first, ingests explicit/NL/scoped/signature definitions into `G3`-isolated scopes with deduplicated latent handles, persists isolated `M1` data artifacts, and renders idempotent `E4b` blocks.
4. **Self-Introspection Telemetry (`record_mindseye_run_telemetry`):** Registers `@rcg/self/mind/*` organs and attributes `ON_TARGET` vs. `ETA_MISCALIBRATION` vs. `EXECUTION_INEFFICIENCY` vs. `MIXED_DRIFT`.

## edge_cases_and_invariants

- **Strict Folder-Backed Module Tree:** Every entry is folder-backed with zero inline YAML sub-node blocks inside `[0_5_0_0]`; all 3 top-level symbols and all 10 `TwoRCGBridge` methods have full folder-backed `CORE`/`CHECK`/`PROGRESS` specs.
- **Canonical Terminology & Lexical Purity:** Uses strictly `Reflective Call Graph` and strictly `super_node`, `node`, `sub_node`, `co-node`, `upstream_premises`, `downstream_dependents`.
- **Two-Door Boundary Discipline:** Only `M1` entry and `M5` exit cross the outer raw-text boundary; all internal module handoffs use `RCGReferenceEnvelope` + `O(1)` `dereference_rcg_refs`.

## design

```yaml
sub_nodes:
  - PlanPlanNodeSpec
  - TwoRCGBridge
  - _strip_prior_notes_header
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
    name: connector
    contract: "Supplies RCGConnectorRegistry, ConnectorBinding, and typed edge archetypes."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Supplies ActiveRCGCircuit multi-round message passing and received_context buffers."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
    name: certainty
    contract: "Supplies 7-axis deterministic certainty scoring and 4D attention_gain_v1 weights."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
    name: belief_revision
    contract: "Manages StratifiedMaxSAT belief revision, falsified node archiving, and Rung 0 protection."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation
    name: dereference_and_validation
    contract: "Pairs assert_reference_only_envelope with TwoRCGBridge.dereference_rcg_refs."
```

```python
# Module exports in Research/pyramid_graph_model/rcg/node.py (compat: two_rcg_bridge.py):
#   - PlanPlanNodeSpec (dataclass)
#   - TwoRCGBridge (class)
#   - _strip_prior_notes_header(raw_text: str) -> str
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
