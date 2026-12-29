# GraphModel: Master North-Star Vision, Cognitive Architecture & Visible Upgrade Roadmap

- **Date:** 2026-12-28
- **Status:** Authoritative Master Architectural Vision & Upgrade Blueprint
- **Lexical Invariant:** Strict PlanPlan ontology and provenance terminology (`super_node`, `node`, `sub_node`, `co-node`, `upstream_premises`, `downstream_dependents`).
- **Companion Implementation Packages:** `Planning/CORE_0.md` (`[0_0]`–`[0_5]`), `Research/pyramid_graph_model/`, `Research/functional_v1/`, `Research/ported_solvers/`, and `Brainstorming/`.

---

## Executive Overview: What GraphModel Aims to Become

`GraphModel` is an architecture for unbounded, self-clarifying, continuously learning machine intelligence built by coupling a dense neural cortex (currently anchored on a single reference checkpoint, `Qwen/Qwen2.5-Coder-14B-Instruct`, `bfloat16`, 48 layers, $d = 5120$) to an **active, Git-versioned, self-referential Relational Concept Graph (`RCG`)**, **scale-invariant multi-basis `Trinity` Pyramids**, **graph-resident mechanical proof and synthesis engines**, and a **meta-learning global custodian (`MindsEye`)**.

Two foundational convictions drive every design choice in `GraphModel`—from immediate module plumbing to its longest-horizon aspirations:

1. **Intelligence Lives Primarily in the Structured Living Graph and Its Continuous Adaptation, Not in Static Monolithic Weights Alone:**
   - A monolithic transformer tangles every concept, habit, and domain rule across billions of shared dense parameters. Left alone, it suffers from context-window ceilings, autoregressive copy-inertia, pretraining word-attractor lock, uncalibrated self-confidence, and catastrophic interference if updated online.
   - By externalizing memory, ontology, provenance, certainty, tools, and **the Mind's own modular organs** into an active graph (`RCG`) whose nodes own local learned translators and communicate natively in continuous latent representations (`Latent-ese`), intelligence scales unboundedly in context depth, domain breadth, and lifetime experience—prioritizing **depth and quality of intelligence over raw haste**.
2. **Every Immediate Engineering Step Must Sit on a Visible Upgrade Path Toward the Full Mind:**
   - Coding is chosen deliberately as the proving ground because code offers crystal-clear structure, formal AST grammars, and objective mechanical falsifiability. However, nothing in `GraphModel` is an ad-hoc coding script: every department (`input_analysis`, `operations_coordinating`, `code_implementation`, `laboratory`, `final_delivery`), every `Trinity` Core, every Pyramid pass, and every certainty axis is constructed so that general engineering, mathematics, scientific modeling, and public-domain world knowledge (`Wikipedia`, open-source repositories, formal literature) plug into the exact same architecture.

```mermaid
flowchart TB
    subgraph Custodianship["MindsEye Meta-Learning & Git-Backed Self-Referential RCG Timeline"]
        ME["MindsEye Custodian<br/>(Global Promotion, ETA vs. Inefficiency Audit,<br/>Canary Rollout & Alpha-Blend Detangling Gate)"]
        GIT["RCG 1: Permanent Model-Agnostic PlanPlan Archive<br/>(Native Git Time Axis + Public/Open-Source Knowledge + Compressed Falsified Archive)"]
        SELF["Self-Referential Mind Subgraph (@rcg/self/mind/*)<br/>(Modules, Prompt Landscapes, Solvers & Specialist Clones as Versioned Nodes)"]
    end

    subgraph Runtime["RCG 2: Active Model-Native Continuous Latent-ese Graph"]
        VAULT["Two-Tier Node Vault<br/>(RAM WarmHeader Keys + Unbounded Disk DeepLatentStack)"]
        CIRCUIT["Active RCG Subgraph Circuit<br/>(Copy-on-Write Per-Node Translators + Directional & Co-Node Message Passing)"]
        CERT["7-Axis Mechanical Input Certainty<br/>Over Smooth Stepping-Sine Continuum f(u)"]
    end

    subgraph Mind["FiveModuleMind (Uniform Fractal Trinity: State + Context + Service Cores with 2D/3D Pyramids)"]
        M1["M1: input_analysis<br/>(Single-Pass Half-Lapped Templated Ingest + @rcg/glossary Scan)"]
        M2["M2: operations_coordinating<br/>(Contact/Ownership Routing, Hidden ETA + Buffer [g=0.0],<br/>3 Global-Up/Down Liaisons)"]
        M3A["M3A: node_design<br/>(Two-Pass Ontology Pyramid: Downward Seeding +<br/>Upward Re-Clustering & Co-Node Signature Lock)"]
        M3B["M3B: node_implementation<br/>(Upward Relevance Filter + Downward ToDo Depth Pyramid +<br/>Focal-Line 3D Debug Pyramid)"]
        M4["M4: laboratory<br/>(verification + Cyclic 4-Solver Board + AutoDataSynthesizer +<br/>20-Questions Tree Trimming + External LLM/Web Research)"]
        M5["M5: final_delivery<br/>(Root-Verified Assembly & Solved-vs-Open ETA Dispatch)"]
    end

    GIT <-->|"On-Demand Translation &<br/>Direct Latent-to-Latent Bridges"| VAULT
    VAULT <--> CIRCUIT
    CERT --> CIRCUIT
    ME <--> GIT
    ME <--> SELF
    SELF --- GIT

    M1 -->|"Populates RCG Once"| CIRCUIT
    CIRCUIT <--> M2
    M2 <-->|"Coder / Lab / Output Liaisons"| M3A
    M3A <--> M3B
    M3B <-->|"Per-Node Contracts &<br/>Typed Leaf Holes"| M4
    M4 -->|"Sacred Rung-0 Observations,<br/>Callable Profiles & Vetoes"| CIRCUIT
    M2 --> M5
```

---

## Pillar 1 — The Fractal Organization of Specialists (`FiveModuleMind` & Orthogonal `Trinity` Cores)

Rather than wiring bespoke pipelines per task, `GraphModel` models cognition after a disciplined, nested organization of domain departments operating over a shared living knowledge graph:

### 1.1 The Universal Module Primitive (`Trinity` of Three Orthogonal Cores + Multi-Basis Pyramids)
Every module and sub-module shares the exact same structural blueprint—its own configuration of a three-Core **`Trinity`**, where every Core shares a common front-door `@rcg` and `@rcg/glossary` mechanical scanner:

1. **`State Core` (Endogenous — Internal to the Module):**
   - Owns the module's slice (`owner` AOR) of the unified `RCG`: verified domain structures, active working hypotheses, structural gaps, and open `needs_reevaluation` flags.
   - Owns internal processing capacity, graph traversal radius (`ZOOM` degrees of separation), and **internal learning-complexity telemetry** (meta/NAS readiness, relativistic complexity barriers, and complexity-budget allocation—analogous to an expert checking their own energy, mental capacity, and depth of mastery before taking on work).
2. **`Context Core` (Exogenous — External Environment Acting on the Module):**
   - Tracks conditions *outside* the module that constrain or redirect its service: incoming priority overrides, external policy/resource boundaries, tool availability, and which co-modules on its contact list are available or waiting.
3. **`Service Core` (Active Task Transformation via Multi-Basis 2D/3D Pyramids):**
   - Performs the module's specialized transformation using invariant `Module Identity` + unified `UP` / `DOWN` prompt template forms projected directly into continuous `Latent-ese`.

### 1.2 The Five Top-Level Departments & Differentiable Routing
1. **`M1` — `input_analysis`:**
   - The *only* module that pyramids the raw incoming request stack. It splits unbounded input streams into line-aligned, 50% half-lapped sections, scans `@rcg` and `@rcg/glossary` (itself a first-class semi-permanent node inside the `RCG` specifying global and context-scoped local meanings), wraps sections into the `Input Analysis` `UP` form, projects into 48-layer `Latent-ese`, runs the full multi-level `Trinity` Pyramid, and ingests the **entire finished Pyramid** (`apex super_node -> intermediate branch nodes -> leaf sub_nodes`) into `@rcg/input_analysis`.
   - Downstream modules never re-pyramid raw input text; they read `@rcg` nodes at their active `ZOOM` altitude and use their own Pyramids strictly on multi-part work orders, candidate evidence, or complex syntheses.
   - **Zero-Recompute Stage Persistence ("Space Is Cheaper Than Time"):** Every major module and stage persists its `RCG` commit and exported KV latent snapshots to disk automatically so downstream iterations, resumptions, or ablations replay unchanged upstream stages in **zero LLM calls**.
2. **`M2` — `operations_coordinating` (and Its Three Selective Global-Up/Down Liaisons):**
   - Strictly owns triage, responsibility routing, and resource projection—never technical planning or code decomposition (which requires `M3`'s deeper domain machinery).
   - Communicates exclusively through three lightweight internal cluster liaisons (**`Coder Liaison`**, **`Lab Liaison`**, **`Output Liaison`**) configured as **Global-Up / Global-Down** Pyramids (at most a single local entry/exit layer), selectively waking only the liaisons implicated by `input_analysis`.
   - **Universal Hidden `ETA + buffer` Lifecycle & `ChronologyInertGate` ($g = 0.0$):** Projects `(ETA_build, ETA_debug, buffer)` hidden strictly from worker modules ($g = 0.0$ in semantic attention so time budgets never bias or rush craftsmanship). `ETA` serves as a universal cross-domain progress governor: when turns exceed `ETA + buffer` without convergence, `M2` triggers a structured **Solved-vs.-Open Escalation Report** for delivery or human/teacher consultation rather than thrashing indefinitely.
   - **Learnable Contact-List & RCG-Ownership Urgency Routing:** Replaces brittle hardcoded `if/elif` routing with differentiable/learnable urgency thresholds at the bottom of `DOWN`: as a Pyramid pass descends, lit-up `RCG` nodes identify their `owner` modules, each contact on the mechanically populated contact list accumulates a routing urgency score, messages fire once urgency crosses a learnable threshold, and ambiguous cases route naturally to `operations_coordinating`.
3. **`M3` — `code_implementation` (Generalizable to Any Domain `*_implementation` Department):**
   - Enforces **PlanPlan-first discipline** ("only implementing what has been planned") across two symmetry-matched Pyramid sub-modules: **`M3A` (`node_design`)** and **`M3B` (`node_implementation`)**, plus human-LLM co-authoring compatibility (since PlanPlan `CORE` records are readable and editable by both humans and LLMs).
4. **`M4` — `laboratory` (with `verification` as One Sub-Module Inside a Broad Scientific Lab):**
   - `verification` (sandboxed test execution and counterexample extraction) is intentionally just **one small slice** of `laboratory`.
   - The full `laboratory` department houses **internal imagination and thought-experiment simulation**, **unbiased pre-generated and on-demand `AutoDataSynthesizer` probing**, **the coordinated cyclic mechanical solver board**, **20-Questions logical tree-trimming**, **curated internet/literature retrieval**, **read-only Messenger consultation rooms for querying stronger external teacher LLMs (`Hydrogen` / flagship models) on data/example synthesis**, and **a perpetual RCG-registered tool foundry** (any diagnostic tool, compiler lowerer flag-inserter, or verifier built by `GraphModel` in the Lab is registered permanently in `@rcg/lab_tools/*` for all future tasks).
5. **`M5` — `final_delivery`:**
   - Gated on root-level verification (or explicit `ETA + buffer` Solved-vs.-Open escalation), packaging verified `node` outputs cleanly for the recipient.

---

## Pillar 2 — The Two-RCG Architecture, Unbounded Vaults & Direct Cross-Model `Latent-ese`

A transformer's continuous internal representation across all layers is strictly richer than discrete words: collapsing thoughts to English text mid-reasoning prematurely collapses multi-hypothesis distributions into a single greedy token stream ("English latent-ese"). At the same time, raw hidden representations are model- and checkpoint-specific. `GraphModel` resolves both truths cleanly through the **Two-RCG Invariant**:

### 2.1 RCG 1 (Model-Agnostic Permanent Archive) vs. RCG 2 (Model-Native `Latent-ese` Runtime)
- **RCG 1 — The Permanent Model-Agnostic Archive on Disk:**
  - The complete, authoritative institutional memory on disk: strict PlanPlan `CORE_*.md` ontology trees, typed `co-node` contracts, `CallableProfile` behavioral tables, solver blueprints, `MindsEye` meta-ledgers, and compressed `falsified_rcg_nodes.jsonl.gz` archives (wrong hypotheses and refuted code attempts are **never deleted**; they are retained in compressed form as negative training and veto priors).
  - Guarantees that **zero institutional knowledge is ever lost** when upgrading or swapping base models (`14B -> 30B+` or future architectures), while allowing direct human inspection and co-design.
- **RCG 2 — The Active Model-Native `Latent-ese` Graph:**
  - **The *only* RCG an active model ever sees during a run.** Nodes live directly in the active model's 48-layer RoPE-aligned `(Key, Value)` coordinate geometry (`LosslessKVLatentServerEngine`), skipping initial vocabulary embedding lookup (`embed_tokens`) and avoiding any Layer-48-into-Layer-0 projection mismatch.
  - As RCG 1 grows to millions of nodes (ingesting public-domain corpora such as `Wikipedia`, open-source `GitHub` repositories, and past engineering campaigns), RCG 1 holds the full unbounded library while RCG 2 translates and caches active neighborhoods on demand inside the **Two-Tier Node Vault**:
    1. **`WarmHeader` (Compact RAM Routing Card):** Pooled `sig64` semantic key, multi-axis certainty vector, mismatch tension, and typed ontology/provenance edges (`super_node`, `sub_node`, `co-node`, `upstream_premises`, `downstream_dependents`, plus distant cross-scale analogy links).
    2. **`DeepLatentStack` (Unbounded Content-Addressed Disk/VRAM Store):** Full 48-layer KV delta slices keyed by `(model_id, session_epoch, content_sha256)`, paged sparsely into GPU memory on demand so memory card size never constrains unbounded input stacks.

### 2.2 Long-Horizon Latent Aspirations: Direct Cross-Model Latent Translation & Mechanical Latent-to-AST Readout
1. **Direct Model-to-Model Latent Translation Bridges (Zero English Round-Trip):**
   - Beyond on-demand translation from RCG 1, distinct models (or successive generations of a specialist and base model) can train lightweight cross-model latent translators $\Psi_{A \to B}: \mathcal{Z}_A \to \mathcal{Z}_B$ over shared RCG 1 anchor concepts—allowing heterogeneous models to exchange nuanced continuous beliefs directly without passing through English prose.
2. **Mechanical Latent-Code to AST Crystallization:**
   - Because formal code is far less interpretive than prose, continuous pre-code latent states can project through deterministic grammar/AST-constrained readout heads (`crystallize_python_ast` and structured operator/variable pointer heads) so conversion to discrete syntax happens **only once at the final leaf boundary**.

### 2.3 Active Graph Intelligence Inside RCG 2 ("Nested Organization of Node Experts")
The `RCG` is not a passive filing cabinet; it is an active neural-symbolic circuit (`ActiveRCGCircuit`):
- **Six-Responsibility Node Contract & Copy-on-Write Node Translators:** Each node owns local learnable low-rank read/write translators mapping between the LLM's hidden stream and that node's local frame. New or routine nodes share archetype translators by pointer (zero parameter bloat) and fork private Copy-on-Write low-rank adapters *only* at hot mismatch frontiers—and nodes themselves can learn to infer clean initializations for newly spawned `sub_nodes`.
- **First-Class Shared `RCGConnector` Archetype Objects (`@rcg/connector/*` in `rcg_connectors.py`):** Rather than duplicating `O(|E|)` relation semantics and 7-axis certainty rules inside every node/line dictionary, `RCGConnectorRegistry` stores canonical `@rcg/connector/<slug>` archetype objects once (`semantic_rule`, `transformation_contract`, 7-axis `base_certainty_profile`, and `ConnectorOperatorHook`) alongside ultra-compact `ConnectorBinding` endpoint records (`65%–85%+` byte savings on 100+ line `Line-Node RCG` circuits). `establish_connectors_from_pyramid` binds edge weights directly from 2D/3D Pyramid interactions, while `ConnectorOperatorHook` provides zero-parameter `scalar_gain` transport today and a forward-compatible `attach_learned_operator` slot so a single shared low-rank relational neural layer (`W_rel`) updates all bindings of that archetype at once.
- **Multi-Step Directional & Cross-Scale Analogy Message Passing:** Active subgraphs run `2`–`4` rounds of directional (`upstream_premises -> downstream_dependents`) and relational (`super_node`/`sub_node`/`co-node`) message passing, plus **cross-scale structural similarity detection** (matching graph motifs across distant regions/scales to unlock structural analogy and physical/mathematical intuition).

---

## Pillar 3 — Scale-Invariant Pyramid Symmetry (Macro Ontology, Micro `ToDo` Depth & Surgical `Focal-Line 3D Pyramid`)

`GraphModel` uses **one single multi-basis Pyramid geometry** (`2d` stride-1 `Local Up` + stride-2 `Global Up` -> `Apex` -> multi-level `Global Down` + `Local Down`, and `block_3d` / `directed_3d` pairwise interaction grids `T[i <- j]` with ResNet `z=0` anchor skips) across four distinct spatial scales:

| Spatial Scale | Module Owner | `Way UP` Job | `Apex` Representation | `Way DOWN` Job |
| :--- | :--- | :--- | :--- | :--- |
| **1. Unbounded Document / Spec Ingestion** | `M1` (`input_analysis`) | Stitch 50% half-lapped templated sections (`Local Up`) and abstract global structure (`Global Up`) with `@rcg/glossary` definitions attached on the input side | Unified task & domain overview (`@rcg/input_analysis/apex`) | Infuse global couplings & flag contradictions into every `branch` and `L0` section without overwriting local literals |
| **2. Macro Ontology Decomposition (Two-Pass)** | `M3A` (`node_design`) | **Pass 2 Up:** View draft co-level `sub_nodes` side-by-side to re-cluster related pieces and spot cross-branch `co-node` seams | Clean, duplicate-free architecture (`20`–`40` lines per leaf) | **Pass 1 Down:** Seed `super_node -> sub_nodes` grounded in `M1` sections + spawn local sub-pyramids on dense branches (zero debug budget). **Pass 2 Down:** Collapse tiny duplicates, lock mutual `co-node` signatures, settle `in_file: true` leaves |
| **3. Micro Function Synthesis (`ToDo` Logical Depth)** | `M3B` (`node_implementation`) | Pair target contract `Section 0` (`anchor_3d`) against `Sections 1..K` (`1`-hop `co-node` code/stubs, `CallableProfile`s, negative vetoes, witnesses, and retrieved RCG analogies), damping distractors (`gain -> 0`) | Focused control-flow & constraint state for one `20`–`40`-line `node` | `1 -> 2 -> 4` fan-out unfolding logical indentation depth: Depth-1 outer logic + `placeholder_<Type>()` / `ToDo` slots -> one Pyramid node per open `ToDo` branch -> atomic AST expressions or `M4` solver holes (`splice_isolated_todo_slot`) |
| **4. Surgical Statement Debugging (`Focal-Line 3D Pyramid` + `Line-Node RCG`)** | `M3B <-> M4` (Escalated Repair) | Deterministically rewrite function into 1-operation-per-line `ANF` via `atomic_line_normalizer.py` (zero LLM prompt friction), build explicit `@rcg/line/<node_id>/L<k>` relational graph (`data_flow_to`, `guards_reachability_of`, `DEAD_CODE_SHADOW_CONFLICT`, `UNCALLED_REQUIRED_SUBNODE`, backward `convergent_culprit_lines`), encode `O(1)` 48-layer KV prefix, and pair `(Focal Line L_i, RCG Evidence E_j)` in `z=0` 3D grid (`NO-OP` `gain -> 0` on innocent lines vs. concrete deltas/deletions on guilty lines) | Reconciled coupled multi-line patch plan across causally linked culprit lines (e.g., `_cond_k` guard clause <-> shadowed downstream branch) | Emit statement replacements or deletions strictly for guilty lines while keeping `100%` of `NO-OP` innocent lines untouched, breaking small-LLM autoregressive copy-inertia; **zero 400-line whole-file debugging at any stage** |

**Hard-Coded Mechanical Atomic Lines & Relational Line-Node RCG (`1 Line = 1 Atomic Operation = 1 RCG Node`):** Asking a small LLM via prompt rules to write one operation per line creates unnecessary generation friction. Instead, the LLM writes natural Python freely during `M3B` synthesis, and a deterministic zero-LLM AST pass (`atomic_line_normalizer.py`) immediately unfolds nested calls inside arguments/returns, chained ternaries, compound short-circuit boolean guards (`_cond_k`), and compound loop conditions (`_wcond_k`) into behaviorally identical 1-operation-per-line code. Every resulting line becomes an addressable node inside `ActiveRCGCircuit` (`rcg_line_relational_graph.py`), turning multi-clause bugs—such as one over-broad branch shadowing a valid downstream branch or a return statement bypassing a required `1`-hop `sub_node`—into explicit `certainty = 1.00` graph edges (`shadows_reachability_of`, `missing_delegation_to`, `fault_converges_on`) before `Focal-Line 3D Pyramid` inspects a single line.

**Organic Scaling Without a Day-One Cold-Start Bottleneck:** In `M3B`'s `Way UP`, `Sections 1..K` work immediately on day one using local `1`-hop `co-node` contracts, `M4` worked witnesses, and solver `CallableProfile`s; as the `RCG` accumulates thousands of solved problems from open-source repositories and past runs, retrieved analogous problems and verified solutions drop into those exact same `Sections 1..K` slots with zero architectural change.

---

## Pillar 4 — Optimal Language Landscapes, Multi-Axis Input Certainty & the Smooth Stepping-Sine Continuum

### 4.1 Optimal LLM Language Landscape & Input-Side Semantic Guardrails
Empirical studies across `7B`–`16B` models proved that `12%`–`40%+` capability swings frequently stem from **word-level pretraining attractor basins** rather than reasoning ceilings (for example: `"summary"` triggering lossy executive TL;DR deletion vs. `"technical brief inside {X} characters"`; `"local exception"` colliding with runtime errors vs. `"conditional special case"`; `"logistics"` evoking physical warehouses vs. `"operations coordinating"`).
- **Compositional Authoring + Fast Zero-Decoding Differentiable Judge:** Because raw discrete token-gradient authoring Goodharts static teacher-forcing (e.g., mutating `"550 characters"` into `"550 words"`), candidate prompt templates are authored compositionally and pre-filtered in `~0.4s` via single-forward-pass contrastive basin margin $\Delta_{\text{basin}}(w)$ and teacher-forced `NLL(gold)` (`r = -0.88` with free-running recall) calibrated with stop-token penalties.
- **Evidence-Sensitivity Attractor-Lock Probe & Neutral Reframing:** When a model exhibits `orig_sim = 1.000` (zero adaptation across contradicting witnesses), a cheap 2-pass probe diagnoses pretraining symbol lock and triggers **neutral identifier renaming** (`func_alpha`, `arg_x`) while preserving the full behavioral docstring—snapping the model out of memorized basins cleanly.

### 4.2 Seven Orthogonal Dimensions of Mechanical Input Certainty
An LLM cannot reliably self-report a numerical confidence score on its own output—yet its decisions shift decisively when **incoming context slices carry mechanically computed, provenance-grounded certainty**. Every statement or handle entering an LLM pass is stamped mechanically (zero LLM self-guessing) across **seven orthogonal axes**:

1. **Direct Empirical / Run Axis (`DIRECT`):** Objective execution and solver facts on the node itself (`1.00` for observed Laboratory `(input -> actual vs. expected)` counterexamples and deterministic solver refutations; Beta-Bernoulli pass posteriors for partially tested code; `<= 0.30` advisory weight for untested `M3A` repair hypotheses so `M3A` remains purely additive and never acts as a lossy summary chokepoint over raw Lab truth).
2. **Directional Graph Association Axis (`ASSOC`):** Certainty inherited via damped propagation along `ActiveRCGCircuit` edges from verified `upstream_premises` and `1`-hop `co-node` `CallableProfile`s, dropping automatically (`FALSIFIED_UPSTREAM`) whenever an upstream premise is refuted.
3. **External Provable Fact Axis (`AXIOM`):** Immutable problem-specification contracts, mathematically proven solver solutions, and verified reference/literature facts (`>= 0.98`).
4. **Scope & Applicability Match Axis (`SCOPE`):** Separates *"true where born"* from *"applicable inside this node's local contract"*—automatically damping true-in-general external facts when a local specification rule overrides them (e.g., `bool != int` in a custom query DSL), defeating attractor lock at the epistemic root.
5. **Coverage & Version-Space Collapse Axis (`COV`):** Distinguishes narrow happy-path consistency (`4/4` toy inputs, huge version-space ambiguity remaining) from boundary-exhausted abundant verification (`500/500` adversarial + mutation probes, version space collapsed).
6. **Epistemic Polarity Axis (`POLARITY`):** Separates **`CONSTRUCTIVE_PRESCRIPTION`** (safe to build upon) from **`HARD_VETO_ONLY`** (falsified trajectories and error traces—forbidding small models from copying tokens out of error messages as positive hints) and **`ADVISORY_HYPOTHESIS`**.
7. **Temporal / Git-Commit Freshness Axis (`FRESH`):** Checks whether every upstream `co-node` contract hash (`contract_commit_sha`) matches the current RCG Git commit (`FRESH_CURRENT_EPOCH = 1.00` vs. `STALE_UPSTREAM_CONTRACT_CHANGED <= 0.40` flagging `[needs_reevaluation]`).

### 4.3 Smooth Differentiable Certainty Continuum & Tri-Coupled Expression
Discrete "rungs" (`Rung 0` sacred observations, `Rung 1` contract axioms, `Rung 2` structural trims, `Rung 3` tentative step guesses) serve strictly as human communication shorthand for bands along a single smooth, strictly monotonic differentiable curve—the **monotonic stepping sine wave**:

$$
f(u) \;=\; u \;-\; \frac{\alpha}{2\pi N}\sin(2\pi N u), \qquad u \in [0, 1], \quad 0 \le \alpha < 1, \quad f'(u) = 1 - \alpha\cos(2\pi N u) \ge 1 - \alpha > 0
$$

forming $N$ soft terrace plateaus with non-vanishing gradient ramps everywhere, driving three coupled physical mechanisms simultaneously:
1. **Belief-Revision Stiffness (`StratifiedMaxSAT`):** Continuous clause weights peel low-certainty `Rung 3` guesses first, auto-relax over-trimmed `Rung 2` operator/constant boxes second, and question `Rung 1` spec readings *only* on irreducible `Rung 0 + Rung 1` `UNSAT` cores—while keeping `Rung 0` observations sacred (`\infty`) and separating structural **Blast Radius** (reverse-PageRank downstream dependency mass) from empirical truth.
2. **4D KV Attention-Gain Masking (`colab_kv_gain_hook.py`):** Continuous per-slice additive log-gain biases inside all 48 attention layers.
3. **Plasticity Shielding ($1 - \text{inertia}$):** Protects high-certainty knowledge from noisy gradient overwrites while opening fast learning gates on uncertain or refuted frontiers.

---

## Pillar 5 — Neural-Symbolic Symbiosis: 20-Questions Tree-Trimming & Coordinated Cyclic Solvers

LLMs excel at semantic framing, nominating relevant callables, and proposing structural decompositions, whereas they are poor mental calculators and brittle exhaustive searchers. Conversely, exact formal solvers achieve `100%` provable synthesis in milliseconds once the combinatorial search tree is trimmed to a tractable leaf box.

1. ** Separation of `M3` Neural Coder vs. `M4` Laboratory Solver Toolset:**
   - Mechanical solvers live strictly inside `M4 Laboratory` as reusable graph-registered tools invoked on leaf `ToDo` holes and verification rounds—never muddled with heuristic LLM multiple-choice guessing.
2. **20-Questions High-Level Logical Tree-Trimming & Active Distinguishing Witnesses ($x^*$):**
   - Rather than brute-forcing astronomical untrimmed spaces, the LLM + `M4` narrow the version space logarithmically ("20 Questions"): bounding operation depth, nominating arbitrary in-scope Python callables (`callable` = any function, method, class, or operator), slicing non-interacting variables, posting `knowably_isnt` negative constraints, and synthesizing **orthogonal distinguishing witnesses $x^*$** where competing candidate programs disagree (including automated compiler/lowerer boundary-flag instrumentation on complex codebases like `PseudoCoup`).
3. **Coordinated Cyclic 4-Solver Shared Board Under Abundant Unbiased Verification:**
   - Four literal, provenance-verified mechanical synthesis engines cooperate sequentially in cycles over one monotonic **`SharedSolverBoard`** (`Research/ported_solvers/` + `mechanical_frame_solver.py`):
     - **Literal Upstream `EUSolver` Port** (divide-and-conquer decision-tree & PBE/CEGIS synthesis),
     - **Literal Upstream `SyPet` Port** (Petri-net reachability over arbitrary reflected API/callable type signatures),
     - **Literal Upstream `Hoogle+ / TyGar` Port** (polymorphic refinement-type Petri-net synthesis & behavioral witness filtering),
     - **`MechanicalFrameSolver`** (multi-sort Z3 `Int`/`Real`/`Bool`/`String` + Python Handle Arena + observational MITM with sound separability pruning + exact rank-checked linear/affine real solver + higher-order `map`/`filter`/`fold` loop combinators).
   - Every solver exports discovered **`CallableProfile`s**, **`PartialSubNode`** branch terms, predicates, and pruned dead-ends onto the `RCG` so Cycle 2+ achieves strictly monotonic cross-solver progress, validated against pre-generated and on-demand **unbiased abundant RNG verifier pools** (`300`–`600+` balanced branch/boundary cases) so 4-seed underdetermination coincidences and lookup-table cheats are rejected immediately.

---

## Pillar 6 — The Self-Referential Mind-in-RCG, Native Git Time Axis & `MindsEye` Meta-Learning

In `GraphModel`'s ultimate design, **the Mind is not separate from its knowledge graph—the Mind itself is a subgraph inside the `RCG` (`@rcg/self/mind/*`) evolving along a native Git time axis**:

1. **Git as the RCG's Native Episodic & Structural Time Axis (`RCGGitTimeAxis`):**
   - Every RCG 1 archive is a real Git repository committing deterministic snapshots across major workflow transitions, structural upgrades, and consolidated learning epochs (`git log`, `git diff`, branching, canary bisecting, and commit-hash dependency freshness).
2. **Self-Referential Organ & Clone Registration (`@rcg/self/mind/*`):**
   - Every department (`M1`..`M5`), sub-module (`M3A`, `M3B`, `Focal-Line 3D Pyramid`, `verification`), prompt template version, solver tool, and specialist clone is registered as a first-class RCG node with its live content/weight SHA-256 hash and causal links to every task commit it participated in.
3. **`MindsEye` Meta-Learning & Longitudinal Governance (`MindsEyeMetaLedger`):**
   - Running periodically / post-stage above the 5 modules (zero hot-loop latency), `MindsEye` acts as both **global RCG custodian** (adjudicating `local/working -> global/settled` promotions across module AORs) and **meta-learning architect** answering concrete empirical questions from `.mindseye/meta_runs.jsonl`:
     - **ETA Accuracy vs. Execution Inefficiency Attribution:** Were missed `ETA`s caused by **`ETA_MISCALIBRATION`** (`M2` underestimated a genuinely deep, zero-waste multi-wave task—updating `M2`'s empirical complexity priors) or by **`EXECUTION_INEFFICIENCY`** (copy-inertia repeats, ungrounded retries, or weak Wave-1 probes leaking defects downstream—targeting the responsible organ for upgrade)?
     - **Smooth Structural & Clone A/B Attribution:** Have recently introduced nodes, prompt landscapes, certainty axes, or specialist clones improved pass rate, token/step efficiency, and calibration relative to prior Git commits without canary regressions?

---

## Pillar 7 — Controlled Continuous Learning, RCG-Guided LLM Detangling & Fractal Specialist Cloning

Continuous learning is undeniably achievable—biological intelligence proves it across an entire planet—provided updates are structurally localized rather than dumped blindly across a tangled dense network:

### 7.1 Graph-Bounded Always-On Plasticity & Contrastive Impasse Breaking
- **Stage 1 (Zero Off-Subgraph Blast Radius):** Always-on, surprise-gated continuous plasticity lives first inside the **sparse active RCG node translators and directional connectors**, scaled by each node's plasticity shield ($1 - \text{inertia}_i$). Updating a concept or relationship updates only the lit-up RCG subgraph, leaving inactive concepts untouched.
- **Stage 2 (Conditional Fast-Weight Impasse Breaking):** When `M4` records a repeated `Rung 0` conflict core alongside low predictive entropy (diagnosing rigid high-confidence neural lock-in), a task-local rank-4 fast adapter $\Delta\theta_{\text{working}}$ applies `1`–`3` contrastive unlikelihood steps against the `falsified_archived` trajectory toward the `Rung 0` witness, consolidated or zeroed post-task by `MindsEye` canary checks.

### 7.2 The RCG as Structural X-Ray & Smooth Alpha-Blended Detangling Teacher for the LLM Cortex
Because the `RCG` explicitly knows which concepts are independent, which `upstream_premises` drive which `downstream_dependents`, and where `co-node` boundaries sit, **the structured `RCG` provides the exact supervisory signal needed to slowly detangle the dense LLM mind itself** in three non-destructive phases:
1. **Phase A — Read-Only RCG Concept Activation Tracing:** Trace how verified `RCG` nodes and independent branches light up internal transformer layers and subspaces across thousands of solver-verified runs.
2. **Phase B — Analytical SVD & Jacobian Cross-Term Decomposition:** Apply linear-algebraic SVD / principal-subspace decomposition to activation covariances and per-branch Jacobians to isolate entangled polysemantic directions where unrelated `RCG` branches interfere.
3. **Phase C — Cloned Sub-Structure Shadowing & Smooth Alpha Blending ($\alpha: 0 \to 1$):** Never destructively shock live weights and invalidate existing RCG translators. Instead, **clone** the target upper-layer transformer sub-structure into $f_{\text{detangled}}(x)$, train orthogonalized projections on the clone, and **smoothly alpha-blend**

$$
f_{\text{live}}(x) \;=\; (1 - \alpha)\, f_{\text{orig}}(x) \;+\; \alpha\, f_{\text{detangled}}(x), \qquad \alpha: 0 \longrightarrow 1
$$

under `MindsEye` canary regression gates while co-adapting RCG node translators smoothly along the ramp.

### 7.3 Biological Cell-Differentiation Specialist Cloning & Hierarchical SVD Delta Diffing
- Any module (`M1`..`M5`) or sub-module (`M3A`, `M3B`, domain verifiers) can **clone and differentiate** into a sharp specialist (e.g., algorithmic Python, compiler internals, formal math proofs, physics simulation, legal/scientific literature synthesis) via ultra-fast transfer learning (`16`–`200` verified trajectories using `(IA)^3` `<0.02%` parameters or rank-`4..8` LoRA).
- **Compact Hierarchical Delta Trees:** Because sibling specialist clones still share substantial structure, deviating clones are diffed hierarchically via SVD into a shared super-module low-rank basis plus sparse specialist residuals:

$$
\Theta_{\text{specialist}} \;=\; \Theta_{\text{base}} \;+\; \Delta_{\text{module\_shared}} \;+\; \delta_{\text{sub\_specialist}}
$$

keeping dozens of domain specialists compact in disk/VRAM while remaining 100% latent-compatible across the shared `RCG` boundary and routed dynamically by `Node SNR`.

---

## Pillar 8 — Visible Upgrade Path: From Today's Live Codebase to the Full North-Star Mind

Every pillar above maps directly onto concrete, non-displacing modules already running or scaffolded in the repository today:

| Architectural Pillar | Live Operational Foundation Today (`Research/pyramid_graph_model/` & `functional_v1/`) | Next Near-Term Upgrade Step | Long-Horizon North-Star Realization |
| :--- | :--- | :--- | :--- |
| **1. Fractal `FiveModuleMind` & `Trinity` Pyramids** | `lossless_trinity_pyramid.py` (`2d` + `anchor_3d`/`block_3d`/`directed_3d`, `State`/`Context`/`Service` Cores, `M1` `@rcg/glossary` scan, `M2` Global-Up/Down liaisons & $g=0.0$ hidden `ETA`, stage checkpoint/resume) | Learned bottom-of-`DOWN` contact urgency thresholds & empirical `ETA` priors from open-source repo census | Self-organizing multi-department hierarchy spawning new domain departments beyond coding |
| **2. Two-RCG & Continuous `Latent-ese`** | `two_rcg_bridge.py` + `rcg_connectors.py` + `latent_engine_lossless.py` (48-layer RoPE-aligned `past_key_values` DAG lineage, Two-Tier Vault, first-class shared `@rcg/connector/*` archetypes + `ConnectorBinding` + `ConnectorOperatorHook`, strict PlanPlan RCG 1 <-> 48-layer KV RCG 2) | Phase-1 learned per-node `LatentReadAdapter` / `LatentWriteHead`, shared `ConnectorOperatorHook` low-rank `W_rel` layers, + AST pointer heads (`Planning [0_0]`) | Direct latent-to-latent cross-model translation bridges ($\Psi_{A \to B}$) & million-node Wikipedia/GitHub RCG 1 library |
| **3. Scale-Invariant `M3A` / `M3B` / `Focal-Line 3D` Pyramids** | `m3a_two_pass_ontology_pyramid.py`, `m3b_todo_depth_pyramid.py`, `per_node_lab_verifier.py`, `atomic_line_normalizer.py`, `rcg_line_relational_graph.py` (Two-Pass ontology, `anchor_3d` context gating, `1->2->4` `ToDo` unfolding, hard-coded AST atomic-line normalizer + `Line-Node RCG` fault-convergence graph + shared-prefix `Focal-Line 3D Pyramid`) | Large-scale `RCG` analogy retrieval populating `Sections 1..K` + human-LLM interactive PlanPlan co-design workflows | Cross-scale graph motif analogy engine discovering isomorphisms across disparate sciences |
| **4. Optimal Language & 7-Axis Input Certainty** | `rcg_input_certainty.py`, `study_input_certainty_decision_shift.py`, `colab_kv_gain_hook.py` (7 mechanical axes, stepping-sine $f(u)$, 4D KV log-gain mask, evidence-sensitivity neutral reframing) | Live multi-task calibration of 7-axis weights & automated `NLL(gold)` differentiable template judge in `MindsEye` | Fully differentiable epistemic message passing across multi-hop latent subgraphs |
| **5. Neural-Symbolic Lab & Solver Foundry** | `Research/ported_solvers/{eusolver_py,sypet_py,hoogle_plus_py}`, `mechanical_frame_solver.py`, `abundant_verifier.py` (`79.8%` 30-task OSS benchmark, cyclic `SharedSolverBoard`, `StratifiedMaxSAT`) | Read-only Messenger teacher-LLM consultation room (`Hydrogen` / flagship example synthesis) & automated compiler boundary-flag tools (`PseudoCoup`) | Autonomous scientific `laboratory` inventing, proving, and registering perpetual `@rcg/lab_tools/*` instruments |
| **6. Git Time Axis & Self-Referential `MindsEye`** | `rcg_git_mindseye_telemetry.py` (`RCGGitTimeAxis` stage commits, `@rcg/self/mind/*` organ hashes, `.mindseye/meta_runs.jsonl` `ETA_MISCALIBRATION` vs. `EXECUTION_INEFFICIENCY` ledger) | Automated `MindsEye` post-run canary comparator gating prompt, certainty, and organ rollouts/rollbacks across Git commits | Closed-loop architectural meta-learning (`MindsEye` proposing, testing, and consolidating structural Mind upgrades) |
| **7. Continuous Plasticity, Detangling & Cloning** | Copy-on-Write node slots, `falsified_rcg_nodes` archive, and full PlanPlan specifications in `Planning/node_0_2_*` & `Planning/node_0_3_*` | Online sparse RCG node-translator gradient updates + activation-covariance SVD tracing on solver-verified trajectories | Cloned upper-layer smooth alpha-blended ($\alpha: 0 \to 1$) cortex detangling + hierarchical SVD delta trees of domain specialist clones |
