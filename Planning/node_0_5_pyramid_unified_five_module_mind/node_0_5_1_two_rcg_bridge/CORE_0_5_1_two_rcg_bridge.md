---
id: graph_model.pyramid_unified_five_module_mind.two_rcg_bridge
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: two_rcg_bridge
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_two_rcg_bridge/CORE_0_5_1_two_rcg_bridge.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: TwoRCGBridge
      designation: code (class)
      in_file: true
    - name: register_glossary_term
      designation: code (method)
      in_file: true
    - name: register_data_artifact
      designation: code (method)
      in_file: true
    - name: extract_and_register_glossary_definitions
      designation: code (method)
      in_file: true
    - name: scan_input_glossary_and_rcg_matches
      designation: code (method)
      in_file: true
    - name: attach_core_front_door_context
      designation: code (method)
      in_file: true
    - name: rcg2_project
      designation: code (method)
      in_file: true
    - name: dereference_rcg_refs
      designation: code (method)
      in_file: true
---

# CORE 0_5_1 — two_rcg_bridge

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.two_rcg_bridge
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- TwoRCGBridge — code (class) *(has_core: false)*
- register_glossary_term — code (method) *(has_core: false)*
- register_data_artifact — code (method) *(has_core: false)*
- extract_and_register_glossary_definitions — code (method) *(has_core: false)*
- scan_input_glossary_and_rcg_matches — code (method) *(has_core: false)*
- attach_core_front_door_context — code (method) *(has_core: false)*
- rcg2_project — code (method) *(has_core: false)*
- dereference_rcg_refs — code (method) *(has_core: false)*

## definition

Central **Two-RCG Bridge** and universal `<1 ms` front-door context scanner (`Research/pyramid_graph_model/two_rcg_bridge.py`), serving alongside `rcg_connectors_and_active_circuit` (`[0_5_9]`) and `rcg_input_certainty` (`[0_5_6]`) as the **Central Active RCG Hub** around which all five modules (`M1`..`M5`) operate. Enforces the Two-RCG invariant coupling `RCG 1` (permanent model-agnostic git-backed PlanPlan archive plus compressed `falsified_rcg_nodes.jsonl.gz`) with `RCG 2` (active 48-layer `past_key_values` cache in `TwoTierLatentVault`), surfaces propagated `ActiveRCGCircuit.received_context` to every module, and runs deterministic zero-LLM glossary ingestion, `G3`-aligned scoped override isolation, deduplicated live latent handle caching, and canonical `E4b` prior-note rendering at every module's front door.

## two_rcg_and_front_door_architecture

1. **Central Active RCG Hub, Two-RCG Synchronization & `O(1)` Dereference-on-Read (`rcg2_project`, `build_active_rcg2_context`, & `dereference_rcg_refs`):**
   - Owns the shared `ActiveRCGCircuit` (`self.circuit`) and `RCGConnectorRegistry` (`self.connector_registry`) bridged from `[0_5_9]`, registering every specification concept, data artifact, `@rcg/ops/*` control state, planned component, draft implementation, test suite, conflict, and empirical observation as a `WarmHeader` (`key_sig64`, tri-coupled certainty `certainty_u`/`certainty_f`/`rung_band`, falsification flag) paired with append-only `DeepStackEntry` KV snapshots and permanent `RCG 1` archive files.
   - `rcg2_project` projects `RCG 1` specifications into `RCG 2` latent handles using canonical `V6` technical-brief abstraction wording (never `"Summarize"`).
   - `build_active_rcg2_context` executes `self.circuit.propagate_messages(rounds=2, active_seed_ids=...)`, maps 7-axis certainty into `4D` KV `attention_gain_v1` weights, and returns BOTH live `RCG 2` latent handles/gains AND the propagated `circuit.received_context` neighborhood notes so downstream modules (`M3A`, `M3B`, `M3C`) genuinely consume active multi-hop RCG messages instead of discarding them.
   - **`dereference_rcg_refs` (`O(1)` Dereference-on-Read Rule):** Resolves received `RCGReferenceEnvelope` `@rcg/...` IDs in `O(1)` in-memory lookups (zero GPU overhead) to pull live 48-layer `RCG 2` KV handles, connected `co-node`/`sub_node` neighborhoods, `[0_5_6]` 7-signal certainty `4D` KV attention gains (`attention_gain_v1`), and `[0_5_9]` multi-hop propagated `circuit.received_context`, enabling strict reference-only inter-module messaging with zero copied payload duplication.
2. **Universal `<1 ms` Front-Door Scanner (`attach_core_front_door_context`):**
   - Wired at the entry of `M1`, `M2`, `M3A`, `M3B`, `M3C`, and `M5` with explicit `scope_node_id` and `source_node_id` provenance, surfacing glossary definitions, confidence-labeled prior notes, and active `circuit.received_context` summaries for the focal node.
   - **Automatic Zero-LLM Glossary Ingestion (`extract_and_register_glossary_definitions`):** Executes BEFORE matching whenever `ingest_definitions=True`. Strips any already-prepended `--- PRIOR NOTES & DEFINITIONS ---` / `Prior Notes & Definitions:` block first so the scanner never re-ingests its own output, then extracts explicit (`DEFINE`, `:=`, bold/backtick), natural-language (`means`, `is defined as`), scoped-override (`For|In|Under <scope>, <Term> ...`), identifier colon definitions, and Python `def`/`class` signatures while strictly filtering structural labels, harness metadata keys, and truncated heading colons.
   - **`G3` Scoped Override Isolation (`register_glossary_term`):** Stores global definitions under `@rcg/global` and narrower overrides under their owning `scope_node_id` inside `_scoped_glossary`. Narrower overrides never silently overwrite `@rcg/global` base definitions and never leak into unrelated `co-node` scopes during lookup.
   - **Deduplicated Live `RCG 2` Latent Handles:** Encodes live glossary latent handles when a backend is present, caching handles by `(term_lower, scope_node_id, definition)` in `_glossary_latent_cache` so repeated front-door scans incur `0` redundant GPU encodes.
   - **Canonical `E4b` Prior Notes Rendering:** Prepends `--- PRIOR NOTES & DEFINITIONS ---` containing `Defined Terms:` (tagged `[scope: <scope>]` for scoped overrides) and `Prior Notes:` displaying real vault certainty and dispute status (`confidence: X.XX`, `foundational` for `>=0.80`, `working note` for `0.50–0.79`, `unverified draft` for `<0.50`, plus `, disputed — needs verification: <reason>` whenever flagged). Strictly idempotent on already-enriched prompts.
3. **Verbatim Data Artifact Registry (`register_data_artifact`):**
   - Persists isolated `M1` verbatim tables/examples/file pointers into `RCG 1` (`data_artifacts/<slug>.json`), registers symbol-indexed retrieval bonuses (`_data_artifact_symbols`), links them via typed `data_for` connectors in `ActiveRCGCircuit`, and projects canonical metadata handles into `RCG 2`.

## co_node_boundaries

- **Upstream Premises:** `M1` concepts, glossary pairs, and isolated data artifacts from `lossless_trinity_pyramid` (`[0_5_0]`); active graph propagation and typed connectors from `rcg_connectors_and_active_circuit` (`[0_5_9]`); 7-axis certainty scores from `rcg_input_certainty` (`[0_5_6]`); epistemic storage from `rcg_epistemic_engine`.
- **Co-Nodes:** Anchors the **Central Active RCG Hub** together with `rcg_connectors_and_active_circuit` (`[0_5_9]`) and `rcg_input_certainty` (`[0_5_6]`), serving front-door context, glossary handles, propagated `circuit.received_context`, and `RCG 2` active subgraphs symmetrically to `lossless_trinity_pyramid` (`[0_5_0]`), `m3a_two_pass_ontology_pyramid` (`[0_5_2]`), `m3b_todo_depth_pyramid` (`[0_5_3]`), `m3c_test_author_pyramid` (`[0_5_4]`), `per_node_lab_verifier` (`[0_5_5]`), and `m5_delivery_and_logistics` (`[0_5_7]`).
- **Downstream Dependents:** Guarantees every module operates against one live, scope-safe, confidence-labeled, multi-hop Active RCG Hub in under `1 ms` without prose bloat or cross-scope contamination.

## design

```yaml
inline:
  TwoRCGBridge:
    description: TwoRCGBridge (code (class)) defined inside two_rcg_bridge.
  register_glossary_term:
    description: register_glossary_term (code (method)) defined inside two_rcg_bridge.
  register_data_artifact:
    description: register_data_artifact (code (method)) defined inside two_rcg_bridge.
  extract_and_register_glossary_definitions:
    description: extract_and_register_glossary_definitions (code (method)) defined inside two_rcg_bridge.
  scan_input_glossary_and_rcg_matches:
    description: scan_input_glossary_and_rcg_matches (code (method)) defined inside two_rcg_bridge.
  attach_core_front_door_context:
    description: attach_core_front_door_context (code (method)) defined inside two_rcg_bridge.
  rcg2_project:
    description: rcg2_project (code (method)) defined inside two_rcg_bridge.
  dereference_rcg_refs:
    description: dereference_rcg_refs (code (method)) defined inside two_rcg_bridge.
```
