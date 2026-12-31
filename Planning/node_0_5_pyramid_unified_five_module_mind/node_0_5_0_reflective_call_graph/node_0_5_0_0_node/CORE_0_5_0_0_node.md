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
    - name: TwoRCGBridge
      designation: code (class)
      has_core: false
    - name: register_glossary_term
      designation: code (method)
      has_core: false
    - name: register_data_artifact
      designation: code (method)
      has_core: false
    - name: extract_and_register_glossary_definitions
      designation: code (method)
      has_core: false
    - name: scan_input_glossary_and_rcg_matches
      designation: code (method)
      has_core: false
    - name: attach_core_front_door_context
      designation: code (method)
      has_core: false
    - name: rcg2_project
      designation: code (method)
      has_core: false
    - name: dereference_rcg_refs
      designation: code (method)
      has_core: false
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

- TwoRCGBridge — code (class) *(has_core: false)*
- register_glossary_term — code (method) *(has_core: false)*
- register_data_artifact — code (method) *(has_core: false)*
- extract_and_register_glossary_definitions — code (method) *(has_core: false)*
- scan_input_glossary_and_rcg_matches — code (method) *(has_core: false)*
- attach_core_front_door_context — code (method) *(has_core: false)*
- rcg2_project — code (method) *(has_core: false)*
- dereference_rcg_refs — code (method) *(has_core: false)*

## definition

Central `TwoRCGBridge`, `O(1)` reference dereferencer, and universal `<1 ms` front-door context scanner (`Research/pyramid_graph_model/rcg/node.py`; compat `two_rcg_bridge.py`). Couples `RCG 1` (permanent model-agnostic git-backed `PlanPlan` archive plus compressed `falsified_rcg_nodes.jsonl.gz`) with `RCG 2` (live 48-layer `past_key_values` cache in `TwoTierLatentVault`), surfaces propagated `ActiveRCGCircuit.received_context` to every module, and executes zero-LLM glossary ingestion, `G3` scoped override isolation, deduplicated latent handle caching, and canonical `E4b` prior-note rendering at module front doors.

## two_rcg_and_front_door_architecture

1. **Central Active `RCG` (`Reflective Call Graph`) Hub Synchronization & `O(1)` Dereference (`rcg2_project`, `dereference_rcg_refs`):**
   - Binds the shared `ActiveRCGCircuit` (`[0_5_0_2]`) and `RCGConnectorRegistry` (`[0_5_0_1]`), registering every specification concept, verbatim data artifact, `@rcg/ops/*` control state, planned component, draft implementation, test suite, conflict, and empirical observation as a `WarmHeader` (`key_sig64`, tri-coupled certainty `certainty_u`/`certainty_f`/`rung_band`, falsification flag) paired with append-only `DeepStackEntry` KV snapshots and permanent `RCG 1` files.
   - `rcg2_project` projects `RCG 1` specifications into `RCG 2` latent handles using canonical `V6` technical-brief abstraction wording (never `"Summarize"`).
   - **`dereference_rcg_refs` (`O(1)` Dereference-on-Read):** Resolves received `RCGReferenceEnvelope` `@rcg/...` IDs in `O(1)` in-memory lookups (zero GPU overhead) to pull live 48-layer `RCG 2` KV handles, connected `co-node`/`sub_node` neighborhoods, `[0_5_0_3]` 7-signal certainty `4D` KV `attention_gain_v1` weights, and `[0_5_0_2]` multi-hop propagated `circuit.received_context`.
2. **Universal `<1 ms` Front-Door Scanner (`attach_core_front_door_context`):**
   - Wired at the entry of `M1`, `M2`, `M3A`, `M3B`, `M3C`, and `M5` with explicit `scope_node_id` and `source_node_id` provenance, surfacing glossary definitions, confidence-labeled prior notes, and active `circuit.received_context` notes for the focal node.
   - **Automatic Zero-LLM Glossary Ingestion (`extract_and_register_glossary_definitions`):** Runs BEFORE matching when `ingest_definitions=True`. Strips any already-prepended `--- PRIOR NOTES & DEFINITIONS ---` / `Prior Notes & Definitions:` block first so the scanner never re-ingests its own output, then extracts explicit (`DEFINE`, `:=`, bold/backtick), natural-language (`means`, `is defined as`), scoped-override (`For|In|Under <scope>, <Term> ...`), identifier colon definitions, and Python `def`/`class` signatures while strictly filtering structural labels, harness metadata keys, and truncated heading colons.
   - **`G3` Scoped Override Isolation (`register_glossary_term`):** Stores global definitions under `@rcg/global` and narrower overrides under their owning `scope_node_id` inside `_scoped_glossary`. Narrower overrides never silently overwrite `@rcg/global` base definitions and never leak into unrelated `co-node` scopes during lookup.
   - **Deduplicated Live `RCG 2` Latent Handles:** Encodes live glossary latent handles when a backend is attached, caching handles by `(term_lower, scope_node_id, definition)` in `_glossary_latent_cache` so repeated scans incur `0` redundant GPU encodes.
   - **Canonical `E4b` Prior Notes Rendering:** Prepends `--- PRIOR NOTES & DEFINITIONS ---` containing `Defined Terms:` (tagged `[scope: <scope>]` for scoped overrides) and `Prior Notes:` displaying real vault certainty and dispute status (`confidence: X.XX`, `foundational` for `>=0.80`, `working note` for `0.50–0.79`, `unverified draft` for `<0.50`, plus `, disputed — needs verification: <reason>` whenever flagged). Strictly idempotent on already-enriched prompts.
3. **Verbatim Data Artifact Registry (`register_data_artifact`):**
   - Persists isolated `M1` verbatim tables/examples/file pointers into `RCG 1` (`data_artifacts/<slug>.json`), registers symbol-indexed retrieval bonuses (`_data_artifact_symbols`), links them via typed `data_for` connectors in `ActiveRCGCircuit`, and projects canonical metadata handles into `RCG 2`.

## co_node_boundaries

- **Upstream Premises:** Initial concepts, glossary pairs, and isolated data artifacts from `m1_input_analysis` (`[0_5_4_0]`); epistemic storage from `rcg_epistemic_engine`.
- **Co-Nodes:** Anchors the Central Active `RCG` Hub together with `connector` (`[0_5_0_1]`), `active_circuit` (`[0_5_0_2]`), `certainty` (`[0_5_0_3]`), and `belief_revision` (`[0_5_0_4]`).
- **Downstream Dependents:** Serves `O(1)` dereferenced `RCGReferenceEnvelope` context (`[0_5_1_1]`), `<1 ms` front-door context, glossary handles, and live `RCG 2` KV subgraphs symmetrically to `M1`..`M5` (`[0_5_4]`).

## design

```yaml
inline:
  TwoRCGBridge:
    designation: code (class)
    description: "Synchronizes permanent RCG 1 archive and live 48-layer RCG 2 KV vault, providing O(1) dereferencing and <1 ms front-door context scanning."
  register_glossary_term:
    designation: code (method)
    description: "Registers a glossary definition in global or G3-isolated node scope with deduplicated live RCG 2 latent handle caching."
  register_data_artifact:
    designation: code (method)
    description: "Persists isolated M1 verbatim data artifacts into RCG 1, indexes retrieval symbols, and links data_for connectors in ActiveRCGCircuit."
  extract_and_register_glossary_definitions:
    designation: code (method)
    description: "Auto-ingests explicit, natural-language, scoped, and signature definitions before matching while filtering prior-note headers and harness metadata."
  scan_input_glossary_and_rcg_matches:
    designation: code (method)
    description: "Matches scoped glossary terms, isolated data artifacts, and prior RCG notes in under 1 ms without cross-scope leaks."
  attach_core_front_door_context:
    designation: code (method)
    description: "Idempotently prepends canonical E4b PRIOR NOTES & DEFINITIONS blocks with confidence labels and propagated received_context at module front doors."
  rcg2_project:
    designation: code (method)
    description: "Projects RCG 1 specification nodes into live 48-layer RCG 2 latent handles using canonical V6 technical-brief phrasing."
  dereference_rcg_refs:
    designation: code (method)
    description: "Resolves RCGReferenceEnvelope @rcg/... IDs in O(1) in memory to KV handles, neighborhoods, certainty gains, and received_context."
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
