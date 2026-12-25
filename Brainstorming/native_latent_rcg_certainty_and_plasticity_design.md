# Native Single-Model Latent RCG, Stratified Certainty Revision, and `MindsEye`-Gated Conditional Plasticity

- **Date:** 2026-12-25
- **Origin:** `@dee` & `@host-vc` discussion in `#virtual-containers` `[admin/GraphModel/brainstorm]` (`seq 8859`–`8895`)
- **Status:** Formal Architectural Design Blueprint
- **Single Reference Base Model:** `Qwen/Qwen2.5-Coder-14B-Instruct` (`bfloat16`, `48` transformer layers, hidden dimension $d = 5120$)
- **Lexical Invariant:** Strict PlanPlan ontology & provenance terminology (`super_node`, `node`, `sub_node`, `co-node`, `upstream_premises`, `downstream_dependents`).

---

## 1. Eliminating "English Latent-ese": Why RCG Requires One Single Model's Native Vector Geometry

In our initial `LosslessFiveModuleMind` prototype (`latent_engine_lossless.py` + `knowledge_rcg_scaffold.py`), RCG communication quietly relied on an **"English latent-ese" shortcut**:
1. A module decoded discrete English or JSON tokens out of its language-model head.
2. We re-tokenized and re-encoded that English text back into a `past_key_values` KV-cache handle (`@rcg://...`).
3. Whenever the mechanical solver (`mechanical_frame_solver.py`) or `M4` Laboratory entered the loop, the model again had to squeeze its internal structural intuition through an English/JSON text serializer, and read English error strings back in.

That shortcut had two fundamental costs:
- **Cross-model portability forced text:** Because every pretrained checkpoint (`Qwen-14B`, `DeepSeek-Coder-V2-Lite`, `DeepSeek-R1-Distill`) has an incompatible hidden basis, supporting hot-swapping across models prevented any RCG node from living natively in hidden space.
- **Autoregressive serialization loss:** Squeezing a multi-variable constraint belief into a single greedy left-to-right token sequence prematurely collapses continuous uncertainty (e.g., locking onto one clockwise vs. counter-clockwise coordinate convention before checking verified boundary observations).

**Architectural commitment (`@dee` `seq 8892`):** Lock onto **one single model** (`Qwen/Qwen2.5-Coder-14B-Instruct`) so RCG nodes live directly inside that model's continuous vector geometry without round-tripping through English prose.

### 1.1 Formal Native Latent RCG Node Representation

Every node $n_i \in \mathcal{V}_{\text{RCG}}$ in the unified address space (`rcg_mindseye_and_full_pyramid_ingest.md` + `rcg_epistemic_engine.py`) is a 7-tuple:

$$
n_i \;=\; \bigl(\, z_i,\; \tau_i,\; r_i,\; (c_i, b_i),\; E_i^{\text{ont}},\; E_i^{\text{prov}},\; \text{meta}_i \,\bigr)
$$

where:
1. **Continuous Latent Payload $z_i \in \mathbb{R}^{K \times d_{\text{rcg}}}$ ($K \in \{4, 8\}$ latent slots):**
   - Emitted directly from upper-middle transformer hidden states $H^{(\ell)} \in \mathbb{R}^{T \times d}$ (e.g., $\ell \in \{32, 40, 48\}$) via a learned cross-attention pooling head (`LatentWriteHead`), **never** decoded to vocabulary tokens.
   - Read back into active module reasoning via a learned `LatentReadAdapter` $\Phi_{\text{read}}: \mathbb{R}^{K \times d_{\text{rcg}}} \to \prod_{\ell=1}^{L} (\mathbb{R}^{K \times d_k} \times \mathbb{R}^{K \times d_v})$ that projects $(z_i, \tau_i, r_i, c_i)$ directly into native multi-layer KV-cache prefix slots. (This directly resolves our `seq 8125` empirical finding that frozen transformers natively attend over multi-layer KV prefixes whereas unadapted `Layer-L -> Layer-0` vector splicing fails.)
2. **Epistemic Role Tag $\tau_i \in \mathcal{T}$:**
   - Discrete typed slot: `bedrock_observation`, `contract_axiom`, `structural_prior` (interaction / non-interaction boundary), `seam_decomposition`, `working_hypothesis`, or `conflict_core`.
3. **Stratified Certainty Rung $r_i \in \{0, 1, 2, 3\}$ & Continuous Posterior $(c_i, b_i) \in [0.02, 0.99] \times [0, 1]$:**
   - $r_i$ sets the qualitative epistemic stratum (Section 2); $c_i$ is the zero-LLM Beta-Bernoulli verification posterior and $b_i$ is the damped reverse-PageRank structural blast radius computed mechanically by `rcg_epistemic_engine.py`.
4. **Orthogonal Graph Edges ($E_i^{\text{ont}}$ vs. $E_i^{\text{prov}}$):**
   - **Ontology & Foveated Context Edges $E_i^{\text{ont}}$:** Containment (`super_node -> node -> sub_node`) plus symmetric `1`-hop associative bridges (`co-node <-> co-node`).
   - **Directed Epistemic Provenance Edges $E_i^{\text{prov}} = (\text{upstream\_premises}_i,\; \text{downstream\_dependents}_i)$:** Explicit causal/logical support pointers recording which premises a hypothesis or seam relies upon.
5. **Custodianship Metadata $\text{meta}_i = (\text{owner}_i, \text{tier}_i, \text{status}_i)$:**
   - `owner` $\in$ `{input_analysis, operations_coordinating, code_implementation, laboratory, final_delivery}`; `tier` $\in$ `{local/working, global/settled}`; `status` $\in$ `{active, needs_reevaluation, falsified_archived}`.

### 1.2 Dual-Head Solver & Laboratory Interface (Zero English Straw)

When a single-section `sub_node` reaches the leaf horizon where deterministic search (`mechanical_frame_solver.py`) or `M4` Laboratory execution applies:
- **Outbound (`Latent -> Formal Solver Spec`):** Instead of asking the LLM to chat in prose and format fragile JSON text, lightweight structured classification/pointer heads over $z_i$ predict:
  - Active operator mask $\hat{m}_{\text{ops}} \in [0, 1]^{|\mathcal{O}|}$ over the registered `@rcg/lab_tools/*` operator library,
  - Variable interaction adjacency matrix $\hat{A}_{\text{vars}} \in [0, 1]^{V \times V}$ (pre-slicing $V$ before solver invocation),
  - Discrete seam/branch template & negative-axiom flags (`knowably_isnt`).
- **Inbound (`Solver Conflict / Witness -> Latent RCG Node`):** When `mechanical_frame_solver.py` returns an `unsat_core` or a `distinguishing_witness` $x^*$, a deterministic `ConflictEncoder` maps `(conflicting_node_ids, witness_inputs, candidate_outputs_A_vs_B)` directly into a `Rung 0` `conflict_core` latent node linked to the exact `upstream_premises` in conflict.

---

## 2. Stratified Certainty Hierarchy & Computational Belief Revision

Human problem-solving does not treat all beliefs as flat text tokens (`@dee` `seq 8883`): you hold a hierarchy of statements at different levels of foundational certainty, test new combinations against what you know, resolve contradictions starting at the *least* certain working guess, and **only question higher-certainty premises when every low-certainty repair still collides**.

### 2.1 The Four Epistemic Certainty Rungs

Every RCG node $n_i$ is assigned an integer stratum $r_i \in \{0, 1, 2, 3\}$ with monotonically decreasing revision weight $w(r_i, c_i, b_i)$:

| Rung $r_i$ | Stratum Name | Examples in Coding & Modelling | Initial Prior $c_0$ | Revision Weight $W_i$ | Who Can Retract / Override |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **`Rung 0`** | **Bedrock Physical Observation** | Verified `(input -> output)` tuples executed in `M4` Lab; Z3 / Python counterexample evaluations | $0.99$ (`\infty` hard clause) | $\infty$ (Sacred) | Never dropped by solver wrappers; only `M4` Lab harness-bug audit can challenge |
| **`Rung 1`** | **Explicit Contract Axiom** | Type signature, explicit `ToDo` postcondition invariants, domain range guards (`k >= 1`, `0 <= i < k`) | $0.82$ | $10^2 \cdot c_i (0.5 + 0.5 b_i)$ | Escalated `[needs_reevaluation]` *only* if `Rung 0 + Rung 1` alone are `UNSAT` |
| **`Rung 2`** | **Structural Framing Prior** | Variable non-interaction slices (`axis` does not mix with `chunk_offset`), seam split topology, trimmed operator subset | $0.60$ | $10^1 \cdot c_i (0.5 + 0.5 b_i)$ | Relaxed automatically when `Rung 0 + Rung 1 + Rung 2` goes `UNSAT` (over-trimming!) |
| **`Rung 3`** | **Tentative Working Hypothesis** | Mental intermediate step values, candidate polarity (`<` vs `<=`, CW vs CCW), guessed `max_ops` depth | $0.35$ | $10^0 \cdot c_i (0.5 + 0.5 b_i)$ | First to be peeled back, flipped, or replaced on any conflict |

### 2.2 Downward-Then-Upward Conflict Resolution Algorithm (Stratified MaxSAT / Tracked `UNSAT` Core)

Let $\mathcal{A} = \mathcal{A}_0 \sqcup \mathcal{A}_1 \sqcup \mathcal{A}_2 \sqcup \mathcal{A}_3$ be the active RCG nodes attached to a single-section synthesis frame. Every constraint fed into `mechanical_frame_solver.py` carries its tracked RCG node ID `rcg_node_id`:

1. **Check Joint Consistency:** Run the solver under tracked assumptions $\mathcal{A}_0 \cup \mathcal{A}_1 \cup \mathcal{A}_2 \cup \mathcal{A}_3$.
   - If `UNIQUE` (or `AMBIGUOUS` resolved by a `distinguishing_witness` $x^*$): commit verified AST, increment Beta posteriors $c_i$ of participating premises (`rcg_epistemic_engine.py`), and return.
2. **Extract Minimal Conflict Core $\mathcal{K} \subseteq \mathcal{A}$:** When `UNSAT`, extract minimal conflicting subset $\mathcal{K}$.
3. **Peel Lowest Certainty Stratum First (`r = 3`, then `r = 2`, then `r = 1`):**
   - **Case A ($\mathcal{K} \cap \mathcal{A}_3 \neq \emptyset$ — Working Hypothesis Error):**
     Retract the minimum-weight node $n^* = \arg\min_{n_i \in \mathcal{K} \cap \mathcal{A}_3} W_i$ (e.g., `14B`'s backwards hand-traced `ccw_270` grid trace), archive $n^*$ to `falsified_rcg_nodes.jsonl.gz` (`status="falsified_archived"`, never deleted!), and re-solve.
   - **Case B ($\mathcal{K} \cap \mathcal{A}_3 = \emptyset$ and $\mathcal{K} \cap \mathcal{A}_2 \neq \emptyset$ — Structural Over-Trimming Error):**
     All tentative traces are already gone, yet `Rung 0` verified I/O tuples + `Rung 2` operator/depth trim still conflict (exactly what happened on `array_split_bounds` when `literals: [1]` and `max_ops` were trimmed too tightly!). Instead of touching `Rung 0` verified examples, the engine **relaxes the `Rung 2` structural box** (`+{0, 1, -1}` basic constants, `max_ops -> max_ops + 1`, widen to adjacent co-domain operators in the same type signature) and records an explicit RCG revision edge (`overtrimmed_prior -> widened_prior`).
   - **Case C ($\mathcal{K} \subseteq \mathcal{A}_0 \cup \mathcal{A}_1$ — Foundational Premise Questioning):**
     Even with untrimmed operators and zero `Rung 3` guesses, the model's `Rung 1` reading of the problem contract contradicts `Rung 0` verified input-output truth! Now — and *only* now — the engine flags the conflicting `Rung 1` contract interpretation node `[needs_reevaluation]`, propagates domino invalidation to its `downstream_dependents`, and forces the model to **re-read the problem specification from scratch** against the contradicting `Rung 0` witness pair.

---

## 3. Unfreezing Learning & `MindsEye`-Gated Conditional Plasticity

### 3.1 Why Full Retraining Is Unnecessary — Phase 1 Offline Unfreezing

`Qwen2.5-Coder-14B` already encodes rich semantic representations of English specifications, Python ASTs, and algebraic invariants. We do **not** retrain the 14B backbone from scratch. Instead, Phase 1 offline training unfreezes only ~`1%–3%` of parameters against mechanically verified trajectories generated by `mechanical_frame_solver.py` over open-source repositories:

1. **Trainable Parameters (Phase 1):**
   - `LatentWriteHead` ($\sim 18\text{M}$ params) + `LatentReadAdapter` ($\sim 45\text{M}$ params projecting RCG nodes into multi-layer KV prefix slots),
   - Structured Solver-Trimming Heads (`op_mask`, `var_interaction_matrix`, `certainty_rung`),
   - Rank-16 LoRA adapters on upper attention/MLP layers ($\ell \in [24..48]$) so the model learns to **attend to `conflict_core` nodes and emit belief-revision moves** natively in latent space.
2. **Self-Play Trajectory Generation (Zero Human Labeling):**
   - Run the model + `mechanical_frame_solver.py` across thousands of single-section open-source functions (`oss_single_section_todo_dataset.json` scaled up).
   - Every time `unsat_core` catches a `Rung 3` polarity slip, relaxes a `Rung 2` over-trim, or escalates a `Rung 1` misread to `28/28` verified truth, that exact `(initial_latent_RCG, conflict_core_node, revised_latent_RCG, verified_AST)` sequence becomes a ground-truth supervised + RL belief-revision trajectory.

### 3.2 Breaking Out of Rigid Thinking: Conditional / Partially-On Online Plasticity (`MindsEye` Gate)

Even after offline RCG training, a fixed-weight small LLM will occasionally hit **rigid attractor lock-in** (`@dee` `seq 8895`): two memorized idioms look nearly identical (or an unfamiliar domain convention clashes with a dominant pretraining habit), and the frozen weights keep regenerating the same wrong basin at high confidence even with a conflict node in context.

Conversely, leaving gradient updates indiscriminately "always on" during inference causes rapid weight drift and catastrophic forgetting on noisy intermediate guesses.

**Forward-Compatible `MindsEye` Conditional Plasticity Architecture:**

1. **Two-Timescale Weights Mirrors Two-Tier RCG (`local/working` vs. `global/settled`):**
   - **Frozen/Slow Backbone + Consolidated Adapter ($\Theta_{\text{settled}}$):** Always stable during routine ticks (`tier = global/settled`).
   - **Ephemeral Task-Local Fast-Weight Delta ($\Delta\theta_{\text{working}}$, rank-4 fast LoRA initialized to $0$):** Lives strictly in `local/working` scope.
2. **Deterministic Plasticity Trigger (When Learning Turns On):**
   Plasticity remains `0` (dormant) on routine problems and turns on **conditionally** only when two objective signals co-occur:
   - **Signal 1 (Verified Epistemic Impasse):** `M4` Lab or `mechanical_frame_solver.py` returns a repeated `Rung 0` conflict core $\mathcal{K}$ across $\ge 2$ belief-revision attempts on the same `sub_node`, **AND**
   - **Signal 2 (Rigid High-Confidence Attractor):** The model's token/latent distribution exhibits low entropy ($H < H_{\text{rigid}}$) on the falsified trajectory — proving it is **confidently stuck**, not merely sampling noise.
3. **Contrastive Conflict-Breaking Step (1–3 Fast Gradient Updates on $\Delta\theta_{\text{working}}$):**
   - Apply 1–3 lightweight contrastive / unlikelihood gradient steps to $\Delta\theta_{\text{working}}$ directly penalizing the `falsified_archived` RCG trajectory while maximizing likelihood of satisfying the `Rung 0` counterexample witness $(x^*, y^*)$. This physically nudges the local hidden landscape out of the rigid memorized basin without touching $\Theta_{\text{settled}}$.
4. **`MindsEye` Consolidation vs. Rollback Gate:**
   - Once the task completes (or fails), **`MindsEye`** audits $\Delta\theta_{\text{working}}$ offline/post-tick:
     - If the fast-weight update resolved a recurring cross-task failure pattern **and** passes a canary regression check on settled RCG tasks without degrading baseline log-likelihood, `MindsEye` distills/merges a damped fraction into $\Theta_{\text{settled}}$.
     - Otherwise (task-quirk adaptation or unverified drift), `MindsEye` zeroes $\Delta\theta_{\text{working}}$ cleanly while preserving the symbolic/latent lesson as a permanent `global/settled` RCG node.

---

## 4. Staged Implementation Path from Current Codebase

1. **Stage 0 (Today — Frozen Single-Model Baseline & Solver Boundary):** Map `Qwen2.5-Coder-14B`'s exact jagged failure distribution across the `260` single-section open-source functions (`oss_260_single_section_sweep_results.json`) and enforce Stratified Rung-0/2/3 recovery in `mechanical_frame_solver.py` wrappers (never dropping `Rung 0` verified traces).
2. **Stage 1 (Formal RCG Trajectory Buffer on `Qwen2.5-Coder-14B`):** Log hidden states $H^{(\ell)}$, RCG provenance edges, and solver `unsat_core` revision traces across `1,000+` open-source single-section functions on Colab A100 + Cloud Tower.
3. **Stage 2 (Phase-1 Adapter Unfreezing):** Train `LatentWriteHead` + `LatentReadAdapter` + rank-16 RCG belief-revision LoRA on `Qwen2.5-Coder-14B`, replacing the "English latent-ese" text-reencoding bridge with direct continuous RCG reads/writes.
4. **Stage 3 (`MindsEye` Conditional Fast-Weight Gate):** Enable conflict-triggered rank-4 $\Delta\theta_{\text{working}}$ fast plasticity on rigid `UNSAT` impasses under `MindsEye` post-task canary gating.
