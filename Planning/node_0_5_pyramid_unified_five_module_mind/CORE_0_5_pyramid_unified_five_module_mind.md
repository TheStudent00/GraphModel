---
id: graph_model.pyramid_unified_five_module_mind
level: 1
status: draft
settled_by: project-lead
supersedes: null
designation: code (package)
node:
    name: pyramid_unified_five_module_mind
    path: Planning/node_0_5_pyramid_unified_five_module_mind/CORE_0_5_pyramid_unified_five_module_mind.md
super_node:
    name: graph_model
    path: ../CORE_0.md
sub_nodes:
    - name: lossless_trinity_pyramid
      path: node_0_5_0_lossless_trinity_pyramid/CORE_0_5_0_lossless_trinity_pyramid.md
    - name: two_rcg_bridge
      path: node_0_5_1_two_rcg_bridge/CORE_0_5_1_two_rcg_bridge.md
    - name: m3a_two_pass_ontology_pyramid
      path: node_0_5_2_m3a_two_pass_ontology_pyramid/CORE_0_5_2_m3a_two_pass_ontology_pyramid.md
    - name: m3b_todo_depth_pyramid
      path: node_0_5_3_m3b_todo_depth_pyramid/CORE_0_5_3_m3b_todo_depth_pyramid.md
    - name: m3c_test_author_pyramid
      path: node_0_5_4_m3c_test_author_pyramid/CORE_0_5_4_m3c_test_author_pyramid.md
    - name: per_node_lab_verifier
      path: node_0_5_5_per_node_lab_verifier/CORE_0_5_5_per_node_lab_verifier.md
    - name: rcg_input_certainty
      path: node_0_5_6_rcg_input_certainty/CORE_0_5_6_rcg_input_certainty.md
    - name: m5_delivery_and_logistics
      path: node_0_5_7_m5_delivery_and_logistics/CORE_0_5_7_m5_delivery_and_logistics.md
    - name: five_module_pyramid_mind
      path: node_0_5_8_five_module_pyramid_mind/CORE_0_5_8_five_module_pyramid_mind.md
    - name: rcg_connectors_and_active_circuit
      path: node_0_5_9_rcg_connectors_and_active_circuit/CORE_0_5_9_rcg_connectors_and_active_circuit.md
---

# CORE 0_5 — pyramid_unified_five_module_mind

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind
- **level:** 1
- **status:** draft
- **designation:** code (package)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [graph_model](../CORE_0.md)

## sub_nodes

- [lossless_trinity_pyramid](node_0_5_0_lossless_trinity_pyramid/CORE_0_5_0_lossless_trinity_pyramid.md) — Core multi-basis 48-layer lossless KV Pyramid engine, canonical prompt-template source of truth, `M1` Input Analysis module, and `M2` Operations Coordinating module (`Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
- [two_rcg_bridge](node_0_5_1_two_rcg_bridge/CORE_0_5_1_two_rcg_bridge.md) — Central **Two-RCG Bridge** and universal `<1 ms` front-door context scanner (`Research/pyramid_graph_model/two_rcg_bridge.py`), serving alongside `rcg_connectors_and_active_circuit` (`[0_5_9]`) and `rcg_input_certainty` (`[0_5_6]`) as the **Central Active RCG Hub** around which all five modules (`M1`..`M5`) operate.
- [m3a_two_pass_ontology_pyramid](node_0_5_2_m3a_two_pass_ontology_pyramid/CORE_0_5_2_m3a_two_pass_ontology_pyramid.md) — Two-Pass Ontology Pyramid planner and structural failure diagnoser (`Research/pyramid_graph_model/m3a_two_pass_ontology_pyramid.py`).
- [m3b_todo_depth_pyramid](node_0_5_3_m3b_todo_depth_pyramid/CORE_0_5_3_m3b_todo_depth_pyramid.md) — Symmetry-matched `M3B` (`node_implementation`) Code Builder, On-Escalation Semantic Compound-Line Simplifier, and AST-Block Repair Report 3D Pyramid (`Research/pyramid_graph_model/m3b_todo_depth_pyramid.py`).
- [m3c_test_author_pyramid](node_0_5_4_m3c_test_author_pyramid/CORE_0_5_4_m3c_test_author_pyramid.md) — Node-scoped `M3C` Test Authoring Pyramid (`Research/pyramid_graph_model/m3c_test_author_pyramid.py`) wired into the Central Active RCG Hub (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`) under the strict reference-only `RCGReferenceEnvelope` contract: it dereferences `M2` `code_implementation_liaison` `@rcg/...` references via `TwoRCGBridge.dereference_rcg_refs` and queries `ActiveRCGCircuit` directly (zero raw-dict bypass), authors executable behavioral `IO_CASES` for every callable `node` (both top-level entrypoints and behavioral helper `sub_node`s) strictly from connected specification rules, `co-node` interface connectors, and isolated `M1` verbatim data `sub_node`s, writes authored `IO_CASES` `node`s and `CONFLICT_FLAGGED_M3B_VS_M3C` conflict `node`s/edges into the Active RCG first, and returns strictly `@rcg/...` references feeding deterministic `M4` Laboratory verification with zero held-out test leakage.
- [per_node_lab_verifier](node_0_5_5_per_node_lab_verifier/CORE_0_5_5_per_node_lab_verifier.md) — Strictly zero-LLM `M4` Laboratory verification engine (`Research/pyramid_graph_model/per_node_lab_verifier.py` paired with `general_lab_verifier.py`) that grounds the Active RCG in empirical reality (`m4_llm_calls == 0`).
- [rcg_input_certainty](node_0_5_6_rcg_input_certainty/CORE_0_5_6_rcg_input_certainty.md) — Deterministic zero-LLM 7-axis mechanical input-certainty engine (`Research/pyramid_graph_model/rcg_input_certainty.py`), serving as the **certainty-weighting pillar of the Central Active RCG Hub** alongside `[0_5_1]` (`two_rcg_bridge`) and `[0_5_9]` (`rcg_connectors_and_active_circuit`).
- [m5_delivery_and_logistics](node_0_5_7_m5_delivery_and_logistics/CORE_0_5_7_m5_delivery_and_logistics.md) — Strictly zero-LLM `M5` Final Delivery, Inter-Module Logistics Bus, PlanPlan RCG 1 Compiler, and Git-Backed `MindsEye` Meta-Telemetry (`Research/pyramid_graph_model/m5_delivery_report.py`, `mind_logistics.py`, `planplan_rcg1_compiler.py`, `rcg_git_mindseye_telemetry.py`).
- [five_module_pyramid_mind](node_0_5_8_five_module_pyramid_mind/CORE_0_5_8_five_module_pyramid_mind.md) — Top-level `M1..M5` Five-Module Pyramid Mind orchestrator (`Research/pyramid_graph_model/five_module_pyramid_mind.py`).
- [rcg_connectors_and_active_circuit](node_0_5_9_rcg_connectors_and_active_circuit/CORE_0_5_9_rcg_connectors_and_active_circuit.md) — Structural connector registry and active multi-hop message-passing engine (`Research/pyramid_graph_model/rcg_connectors.py` coupled with `ActiveRCGCircuit`) forming the active graph core of the **Central Active RCG Hub** alongside `two_rcg_bridge` (`[0_5_1]`) and `rcg_input_certainty` (`[0_5_6]`).

## definition

Non-displacing Pyramid-Unified Five-Module Mind package under `Research/pyramid_graph_model/` organized as a **star/hub topology centered on the Central Active RCG Hub** (`[0_5_1]` `two_rcg_bridge` + `[0_5_9]` `rcg_connectors_and_active_circuit` + `[0_5_6]` `rcg_input_certainty`). Every module — `M1` Input Analysis, `M2` Operations Coordinator (`ChronologyInertGate` $g = 0.0$ + three dedicated `local_depth=0` liaisons: `code_implementation_liaison`, `laboratory_liaison`, `final_delivery_liaison`), `M3` Code Implementation (`M3A` Two-Pass Ontology Planner, `M3B` Code Builder + On-Escalation Semantic Compound-Line Simplifier + AST-Block Repair Report 3D Pyramid, and `M3C` Node-Scoped Test Authoring Pyramid), strictly zero-LLM `M4` Laboratory, and strictly zero-LLM `M5` Final Delivery & PlanPlan Compiler — orbits the Hub under a **Strict Reference-Only RCG Message-Passing Contract**: every inter-module and `M2` liaison handoff transmits strictly a uniform `RCGReferenceEnvelope` of `@rcg/...` node IDs (never raw copied prose, code strings, test strings, failure tracebacks, or ad-hoc side-channel payload dicts), adhering to **Write-Before-Send** into the Central Active RCG Hub, `O(1)` **Dereference-on-Read** (`TwoRCGBridge.dereference_rcg_refs`) over 48-layer RoPE-aligned `past_key_values` (`attention_gain_v1`) and Two-RCG (`RCG 1` permanent git-backed PlanPlan archive + `RCG 2` active KV cache), **only two outer-door exceptions** (`M1` raw external task ingestion and `M5` final compiled artifact emission), and deterministic enforcement via `assert_reference_only_envelope`. Enforces four settled operational pillars: (1) verbatim canonical `V6` (`UP`), `B3` (`DOWN`), and `E4b` (`PRIOR NOTES & DEFINITIONS`) plain-English prompts across every module with zero `"summary"`/`"summarize"` and zero internal jargon, (2) universal `<1 ms` front-door scanning with automatic pre-match glossary ingestion, `G3` scoped override isolation, deduplicated live `RCG 2` handles, and `E4b` certainty/dispute labels, (3) strictly zero-LLM `M4` verification paired with `M3C` behavioral testing, anti-rubber-stamp certainty separation, and `CONFLICT_FLAGGED_M3B_VS_M3C` preservation as typed RCG conflict nodes/edges, and (4) `M1` Rules-vs-Verbatim-Data isolation plus mandatory raw intermediate-artifact and RCG-state audits at every stage.

## central_active_rcg_hub_and_horizons

1. **Star/Hub Read-Write Topology & Strict Reference-Only Messaging Around the Active RCG:**
   - **Central Active RCG Hub (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`):** Unifies permanent `RCG 1` PlanPlan storage, live 48-layer `RCG 2` KV memory, shared `RCGConnector` archetypes + compact `ConnectorBinding`s, multi-hop `ActiveRCGCircuit` propagation (`propagate_messages` -> `circuit.received_context`), 7-axis mechanical certainty mapped over the smooth stepping-sine continuum into `4D` KV attention gains (`attention_gain_v1`), `O(1)` in-memory `TwoRCGBridge.dereference_rcg_refs` resolution, and `<1 ms` front-door glossary/prior-note scanning.
   - **Write-Before-Send, `RCGReferenceEnvelope`, & Dereference-on-Read:** A module cannot communicate any spec rule, glossary entry, isolated `@rcg/input_analysis/data/*` artifact, `M2` `@rcg/ops/*` scheduling/budget state, planned component, draft code, test suite, `CONFLICT_FLAGGED_M3B_VS_M3C` conflict, or `M4` empirical verdict/failure trace unless it first writes that artifact as a proper RCG node + typed `RCGConnector` edge + certainty score + live 48-layer KV handle in the Hub and emits strictly an `RCGReferenceEnvelope` (`sender_ref`/`sender_module`, `receiver_ref`/`receiver_module`, `target_ref`, `ref_ids`, `relation`/`intent`, optional `control_ref` -> `@rcg/ops/...`). Receivers call `TwoRCGBridge.dereference_rcg_refs` to resolve `@rcg/...` IDs in `O(1)` in memory with zero GPU overhead. Only two outer-door exceptions exist: (a) raw external task input entering `M1` (immediately ingested into Active RCG nodes before any internal envelope is emitted), and (b) final compiled output artifacts leaving `M5` to disk or post-hoc Cloud Tower verification. Every internal envelope is guarded by `assert_reference_only_envelope` (`[0_5_7]`).
   - **Every Module Orbits the Hub:** `M1` ingests raw outer-door input into the initial RCG (concepts, rules, scoped glossary, verbatim `@rcg/input_analysis/data/*` nodes, live KV handles, typed links) and emits `@rcg/...` references to `M2`; `M2` writes `@rcg/ops/*` scheduling/budget state, reads live RCG state, and dispatches focused `RCGReferenceEnvelope` handoffs via its three `local_depth=0` liaisons; `M3A` grows, deduplicates, and prunes the structural RCG directly while dereferencing upstream `@rcg/...` refs and consuming `circuit.received_context`; `M3B` dereferences live `ActiveRCGCircuit` neighborhoods + `circuit.received_context` weighted by 7-axis certainty -> `attention_gain_v1` and writes implementations/failure lessons back before emitting refs; `M3C` queries `ActiveRCGCircuit` directly via dereferenced refs and writes `M3B-vs-M3C` conflicts as typed RCG conflict nodes/edges; `M4` grounds dereferenced target refs empirically with `0` LLM calls (sacred `Rung 0` truth, `StratifiedMaxSAT` belief revision, falsification archiving, `structural-only` anti-rubber-stamp, typed blame routing along RCG connectors); `M5` receives strictly settled `@rcg/...` refs from `final_delivery_liaison` and compiles the settled RCG with `0` LLM calls into final outer-door deliverables + strict `0/0` PlanPlan `RCG 1`, feeding `MindsEye` telemetry back into `@rcg/self/mind/*`.
2. **Three-Horizon Active RCG Map:**
   - **Horizon 1 — Active Today:** Two-RCG sync, `ActiveRCGCircuit` + `RCGConnectorRegistry`, 2-round `propagate_messages`, 7-axis certainty -> `4D` `attention_gain_v1`, `StratifiedMaxSAT` belief revision & falsification archiving, and `<1 ms` front-door scanner with auto-glossary ingestion & `G3` scoped overrides.
   - **Horizon 2 — Wired Immediately in Phase B:** Enforcing strict reference-only `RCGReferenceEnvelope` handoffs (`Write-Before-Send`, `TwoRCGBridge.dereference_rcg_refs` `O(1)` Dereference-on-Read, `assert_reference_only_envelope` zero raw-payload leak gate across all `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` routes); consuming propagated `circuit.received_context` inside `M3A`, `M3B`, and `M3C`; connecting `M3C` directly to `ActiveRCGCircuit`; writing `M3B-vs-M3C` disagreements as explicit typed RCG conflict nodes/edges; and routing `M4` empirical blame straight to implicated `sub_nodes` along typed RCG connectors.
   - **Horizon 3 — Next Horizon Bridged via `ConnectorOperatorHook`:** Because every inter-module message is already a first-class `@rcg/...` reference riding over typed connectors, attaching `[0_0_0]` per-node learned latent translators (`node_latent_translators`), `[0_2_0]` sparse online RCG plasticity / credit routing (`sparse_subgraph_online_plasticity`), and future learned urgency/contact routing onto `ConnectorOperatorHook.attach_learned_operator` requires zero protocol rewrite.

## module_architecture

1. **Core Pyramid, `M1` Input Analysis & `M2` Coordinator (`[0_5_0]` `lossless_trinity_pyramid.py`):** Executes 2D/3D Lossless Multi-Basis Pyramid transport (`Local Up`, `Global Up`, `Global Down`, `Local Down`, `Directed/Block 3D` + ResNet `z=0` skip) using verbatim `V6`/`B3`/`E4b` templates and canonical 5-module/3-liaison identities. `M1` (entry outer-door exception) ingests raw external task input immediately into the initial Active RCG (separating Rules & Concepts from Verbatim Data/Artifacts `@rcg/input_analysis/data/<name>`, filtering harness metadata, preserving multi-line colon-heading definitions, and registering live `RCG 2` handles + typed connectors) and emits strictly an `RCGReferenceEnvelope` of `@rcg/...` refs to `M2`; `M2` writes scheduling/budget state into `@rcg/ops/*` nodes, reads live RCG state, and dispatches strictly `RCGReferenceEnvelope` packets of `@rcg/...` refs through its three dedicated `local_depth=0` liaisons (`code_implementation_liaison`, `laboratory_liaison`, `final_delivery_liaison`).
2. **Two-RCG Bridge & Universal Front-Door Scanner (`[0_5_1]` `two_rcg_bridge.py` — Hub Pillar 1):** Synchronizes `RCG 1` and `RCG 2` via `TwoTierLatentVault`, provides `dereference_rcg_refs` for `O(1)` in-memory dereferencing of `RCGReferenceEnvelope` `@rcg/...` IDs to live 48-layer `RCG 2` KV handles, connected `co-node`/`sub_node` neighborhoods, `[0_5_6]` 7-signal certainty `4D` `attention_gain_v1` weights, and propagated `circuit.received_context` (zero GPU overhead), and runs `attach_core_front_door_context` in `<1 ms` at the front door of every module (`M1`, `M2`, `M3A`, `M3B`, `M3C`, `M5`), ingesting new definitions before matching, isolating `G3` scoped overrides from `@rcg/global`, caching live `RCG 2` handles, and rendering canonical `E4b` confidence/status blocks idempotently.
3. **`M3A` Two-Pass Ontology Planner (`[0_5_2]` `m3a_two_pass_ontology_pyramid.py`):** Reads `M1` RCG nodes + propagated `circuit.received_context` and runs Pass-1 downward seeding and Pass-2 upward re-clustering/downward settling directly against `RCG 1`/`RCG 2` with all `mix_batch` ops routed through `V6`/`B3`/`E4b` and plain-English prompts containing zero internal jargon and zero copyable placeholders. Enforces 1:1 required top-level symbols, non-recursive dependency-edge deduplication (emitting typed `depends_on` connectors whenever a proposed `sub_node` matches an existing top-level `co-node` or `super_node`), complete parameter signatures, and enforced Pass-2 merge pruning.
4. **`M3B` Code Builder, On-Escalation Simplifier & Repair Report 3D Pyramid (`[0_5_3]` `m3b_todo_depth_pyramid.py`):** Queries `ActiveRCGCircuit` for 1-hop `co-node` neighborhoods, propagated `circuit.received_context`, solver witnesses, negative constraints, and failure traces weighted by `[0_5_6]` 7-axis certainty -> `4D` KV `attention_gain_v1`, and synthesizes idiomatic, single-helper-scoped Python via `ToDo`-depth `Way DOWN` unfolding with positive stdlib import guidance and deterministic future-import stripping. Keeps Round-0 code clean of mechanical ANF clutter; on Round-1+ escalation or dense/golfed compound lines, activates a small specialized LLM **On-Escalation Semantic Compound-Line Simplifier** to unpack compound statements into semantically named simple lines. Short-circuits simple missing-symbol mismatches before 3D escalation, runs the logical AST-block **Repair Report 3D Pyramid** (`~8`–`10x` faster with `100%` line coverage), performs coherent whole-`node` rewrites while distinguishing local vs. invoked `sub_node` defects, and writes implementations and failure lessons back into the Active RCG.
5. **`M3C` Node-Scoped Test Authoring Pyramid (`[0_5_4]` `m3c_test_author_pyramid.py`):** Queries `ActiveRCGCircuit` directly for connected spec rules, isolated `M1` data `sub_node`s, `co-node` interface connectors, and propagated `circuit.received_context` to author grounded behavioral `IO_CASES` for both top-level entrypoints and behavioral helper `sub_node`s using canonical `V6`/`B3`/`E4b` `UP`/`DOWN`, writing any `M3B`-vs-`M3C` disagreement back into the Active RCG as an explicit typed `CONFLICT_FLAGGED_M3B_VS_M3C` node and connector edge without silent test deletion.
6. **Zero-LLM `M4` Laboratory (`[0_5_5]` `per_node_lab_verifier.py` + `general_lab_verifier.py`):** Grounds the Active RCG empirically with strictly `0` LLM calls over `M3C` cases, `M1` worked examples, `SharedSolverBoard`, and `StratifiedMaxSAT` belief revision. Stamps sacred `Rung 0` truth onto empirically verified RCG nodes, retracts contradicted working assumptions, archives falsified RCG nodes, prevents high-certainty rubber-stamping of syntax-only checks on behavioral helpers (`structural-only`), and routes `sub_node`-implicated failures directly along typed RCG connectors to repair the blamed `sub_node`.
7. **7-Axis Mechanical Input Certainty (`[0_5_6]` `rcg_input_certainty.py` — Hub Pillar 3):** Scores dereferenced `RCGReferenceEnvelope` target nodes, `RCGConnector` bindings, and propagated `circuit.received_context` across all 7 deterministic axes over the smooth monotonic stepping-sine continuum to produce `4D` `attention_gain_v1` weights aligned to plain-English interface keys.
8. **Zero-LLM `M5` Delivery, Logistics, PlanPlan Compiler & Telemetry (`[0_5_7]`):** Enforces strict reference-only `RCGReferenceEnvelope` transport and `assert_reference_only_envelope` in `mind_logistics.py` with zero raw payload leaks; `M5` receives strictly settled `@rcg/...` refs from `final_delivery_liaison`, compiles the settled Active RCG with `0` LLM calls (`m5_delivery_report.py`, strict `0/0` `planplan_rcg1_compiler.py`) into final output files (the exit outer-door exception), and writes Git-backed `MindsEye` meta-telemetry (`rcg_git_mindseye_telemetry.py`) back into `@rcg/self/mind/*`.
9. **Top-Level Orchestrator (`[0_5_8]` `five_module_pyramid_mind.py`):** Orchestrates the star/hub topology around `[0_5_1]` + `[0_5_9]` + `[0_5_6]` with strict reference-only `RCGReferenceEnvelope` handoffs passing `assert_reference_only_envelope` at every stage, every-major-step checkpointing, zero held-out/task leaks, mandatory raw intermediate-artifact and Active RCG quality audits after every stage, and post-hoc Cloud Tower grading.
10. **RCG Connectors & Active Circuit (`[0_5_9]` `rcg_connectors.py` + `ActiveRCGCircuit` — Hub Pillar 2):** Owns shared `RCGConnector` archetypes, compact `ConnectorBinding`s, `RCGConnectorRegistry`, multi-hop `ActiveRCGCircuit.propagate_messages` -> `circuit.received_context`, typed dependency/interface/conflict/blame edges, and `ConnectorOperatorHook` bridges to `[0_0_0]` learned latent translators and `[0_2_0]` sparse online RCG plasticity.

## superseded_legacy_modules

- **`atomic_line_normalizer.py` & `rcg_line_relational_graph.py` (Superseded):** The unconditional Round-0 mechanical A-Normal Form rewriter (`_step_k` / `_cond_k` / `_wcond_k` temporary expansion) and line-by-line `NO-OP` delta patch grid are retired from the active runtime path. They are superseded inside `[0_5_3]` (`node_0_5_3_m3b_todo_depth_pyramid`) by the meet-in-the-middle **On-Escalation Semantic Compound-Line Simplifier** (preventing code-golfing and exposing compound expressions cleanly only when debugging escalates) paired with the logical AST-block **Repair Report 3D Pyramid** -> coherent whole-`node` rewrite.

## design

```yaml
sub_nodes:
- lossless_trinity_pyramid
- two_rcg_bridge
- m3a_two_pass_ontology_pyramid
- m3b_todo_depth_pyramid
- m3c_test_author_pyramid
- per_node_lab_verifier
- rcg_input_certainty
- m5_delivery_and_logistics
- five_module_pyramid_mind
- rcg_connectors_and_active_circuit
```
