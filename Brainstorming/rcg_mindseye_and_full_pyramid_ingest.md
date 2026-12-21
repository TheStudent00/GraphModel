# Unified RCG Address Space, `MindsEye` Custodianship, and Full-Pyramid RCG Ingestion

- **Date:** 2026-12-21
- **Origin:** `@dee` & `@host-vc` discussion in `#virtual-containers` `[admin/GraphModel]` (`seq 8232`–`8251`)
- **Status:** Architectural Design Note

## 1. Orthogonal `State Core` vs. `Context Core` Boundary

Earlier iterations of `FiveModuleMind` blurred `State Core` and `Context Core` by feeding both Cores the same `overview[t]` summary, asking both for freeform 3–5 line summaries, and placing internal capacity (`active_fund` / `ZOOM`) inside `Context Core`. Separating internal module state from the external operating environment makes the two Cores genuinely orthogonal:

1. **`State Core` (Endogenous — Inside the Module):**
   - Owns the module's **accumulated structured knowledge (`RCG`)** across ticks and tasks (verified domain facts, active hypotheses, diagnosed failure causes, and open structural gaps).
   - Owns **internal processing capacity and resolution (`ZOOM` / active budget)** — deciding whether current graph resolution suffices or needs deeper expansion.
2. **`Context Core` (Exogenous — Outside the Module):**
   - Tracks **external situational conditions acting on the module**: incoming request priority, external constraints/restrictions, available tools and co-modules, and downstream routing recipients — insulated from low-level domain details.

## 2. Ontology Tree Backbone + Cross-Branch `RCG` Shortcuts (`k`-Hop Spreading Activation)

A chronological prose stack (`private_stack`) cannot be traversed deterministically and degrades across tasks. Replacing flat prose diaries with an **ontology tree backbone (`super_node -> node -> sub_node`) augmented with cross-branch `RCG` reference edges** turns module memory into a mechanically navigable small-world graph:

- **Tree Backbone (`super_node` / `node` / `sub_node`):** Provides clean hierarchical containment, canonical naming, and multi-altitude organization.
- **Cross-Branch `RCG` Shortcut Links:** Connect conceptually coupled nodes that otherwise sit many tree hops apart across separate ontology branches (e.g., linking a lexical token-packing `sub_node` directly to a bytecode traceback-unwinder `sub_node` in another branch).
- **Mechanical `k`-Hop Retrieval (`ZOOM` as Graph Radius):** Deterministic lookup lights up initial seed nodes matching active task terms (`0–1` degrees of separation). When verification fails or a step proves difficult, `ZOOM: IN` mechanically expands `k -> k + 1` degrees of separation outward along both `super_node`/`sub_node` edges and cross-branch `RCG` links without requiring LLM guesswork to search distant branches.

## 3. Unified RCG Address Space (`owner` + `tier`) & `MindsEye` Custodianship

Rather than maintaining disconnected local and global graphs that drift out of sync, all nodes live in **one unified RCG address space** governed by two per-node metadata fields:

- **`owner` (Area of Responsibility / AOR):** Which module maintains the node.
- **`tier` (`local/working` vs. `global/settled`):** Immediate module scratchpad/working expertise vs. verified cross-module truth.

Operational rules:
1. **Zero-Gate Local Updates:** Each module reads and updates its own `local/working` nodes directly on every tick with zero hot-loop latency.
2. **Shared Read & Cross-Linking:** Any module's `k`-hop traversal can read `global/settled` nodes so all modules share one common operating picture.
3. **`MindsEye` as Periodic Global Custodian:** No module unilaterally overwrites `global/settled` truth or another module's AOR. Modules emit proposed promotions or cross-AOR change requests (`PROPOSE_GLOBAL`), and **`MindsEye`** runs above the 5 modules (periodically / end-of-tick / post-verification so it adds zero per-step latency) to adjudicate cross-AOR updates, promote verified findings to `global/settled`, and maintain global ontology coherence.

## 4. Full-Pyramid RCG Ingestion (`apex super_node -> branch nodes -> leaf sub_nodes`)

Previously, `graph_model_v2.py` built a multi-level Pyramid and discarded all upper levels, ingesting only flat `local_down[0]` leaves. Ingesting the **entire finished Pyramid** (`apex super_node -> intermediate branch nodes -> leaf sub_nodes`) directly into the RCG yields two immediate structural wins:

1. **Relieves the `DOWN` `sub_node` Space Squeeze:** When upper Pyramid levels were discarded, every `sub_node` had to copy general system-wide rules into its own character budget or lose them. Keeping the `super_node` and intermediate `node` levels alive 1–2 hops above in the RCG lets general invariants remain on the `super_node`, so `DOWN` only records `sub_node`-specific ground truth, resolved cross-node interfaces, and `Conflict:` notes.
2. **Multi-Resolution Navigation Out of the Box:** Pairing each Pyramid node with a short topic handle/slug and explicit cross-branch `RCG` links turns every Pyramid pass directly into a browsable multi-altitude RCG subtree ready for automated `nav`, `query`, and `k`-hop spreading activation.
