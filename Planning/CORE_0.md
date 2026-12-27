---
id: graph_model
level: 0
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
node:
    name: graph_model
    path: Planning/CORE_0.md
    repo: GraphModel
super_node: null
sub_nodes:
    - name: active_rcg_intelligence
      path: node_0_0_active_rcg_intelligence/CORE_0_0_active_rcg_intelligence.md
    - name: certainty_rungs_and_solver
      path: node_0_1_certainty_rungs_and_solver/CORE_0_1_certainty_rungs_and_solver.md
    - name: continuous_learning_and_detangling
      path: node_0_2_continuous_learning_and_detangling/CORE_0_2_continuous_learning_and_detangling.md
    - name: module_cloning_and_specialization
      path: node_0_3_module_cloning_and_specialization/CORE_0_3_module_cloning_and_specialization.md
    - name: functional_v1_research
      path: node_0_4_functional_v1_research/CORE_0_4_functional_v1_research.md
---

# CORE 0 — graph_model

## metadata

- **id:** graph_model
- **level:** 0
- **status:** draft
- **designation:** grouping
- **settled_by:** project-lead
- **supersedes:** null

## super_node

*(none — tree root)*

## sub_nodes

- [active_rcg_intelligence](node_0_0_active_rcg_intelligence/CORE_0_0_active_rcg_intelligence.md) — Transforms `RCG` (`rcg_epistemic_engine.py` + `latent_engine_lossless.py`) from a passive KV-cache store into an active graph intelligence circuit whose nodes own local learnable translators and whose directional/relational connectors execute multi-step predictive and credit-routing message passing.
- [certainty_rungs_and_solver](node_0_1_certainty_rungs_and_solver/CORE_0_1_certainty_rungs_and_solver.md) — Formalizes and wires the computational logic bridge between `RCG`'s smooth differentiable certainty continuum (with `Rung 0`..`Rung 3` as human shorthand for priority bands) and deterministic deductive/SMT synthesis (`mechanical_frame_solver.py` + `M4` Laboratory on Cloud Tower).
- [continuous_learning_and_detangling](node_0_2_continuous_learning_and_detangling/CORE_0_2_continuous_learning_and_detangling.md) — Realizes safe, controlled, always-on continuous learning by placing fast plasticity in the sparse `RCG` graph circuit first and sequencing `Qwen2.5-Coder-14B` cortex detangling through read-only tracing, SVD subspace X-ray decomposition, and canary-gated cloned-structure alpha blending.
- [module_cloning_and_specialization](node_0_3_module_cloning_and_specialization/CORE_0_3_module_cloning_and_specialization.md) — Extends `FiveModuleMind`'s standardized `Module` / `Trinity` abstraction (`QwenGraphRCG/Planning/node_0_4_five_module_mind`) with biological cell-differentiation style cloning, fast low-rank transfer, and compact hierarchical diffing ($\Theta_{\text{base}} + \Delta_{\text{module}} + \delta_{\text{sub\_specialist}}$) so dozens of specialist clones stay compact in VRAM and on disk while preserving shared `RCG` latent compatibility.
- [functional_v1_research](node_0_4_functional_v1_research/CORE_0_4_functional_v1_research.md) — Non-displacing Functional v1 research implementation under `Research/functional_v1/` coupling the Two-Tier Node Vault (`WarmHeader` + SHA-256 cached `DeepStackEntry` KV store), smooth tri-coupled certainty gating (`Rung 0`..`Rung 3` with sacred `Rung 0` observation `co-node` separation and Copy-on-Write node differentiation), native 4D additive log-gain KV attention masking on Colab A100 (`colab_kv_gain_hook.py`), cached Z3/MITM `FrameBlueprint` solving (`SolverCoNodeBridge`), general recursive abundant verification with on-demand differential probing and static termination analysis (`abundant_verifier.py`), and auditable closed-loop CEGIS execution (`FunctionalV1Orchestrator`, `run_single_task_audit.py`, `run_handful_audit.py`, `run_sweep_v1_4.py`) against `Qwen/Qwen2.5-Coder-14B-Instruct` on Colab A100 and Cloud Tower.

## definition

Top-level architectural and implementation plan for `GraphModel`: a single-model native continuous-latent `FiveModuleMind` (`Qwen/Qwen2.5-Coder-14B-Instruct` base cortex coupled to an active, continuously learning `RCG` graph brain, deterministic `M4` Laboratory / Z3 frame solvers, `MindsEye` custodianship, and clonable specialist modules). Cross-references prototype implementations in `QwenGraphRCG/`, live runtime modules in `five_module_mind_runs/`, and design notes in `Brainstorming/`.

## architecture_invariants

1. **Single Base Manifold (`Zero English Latent-ese`):** Lock onto one single pretrained base checkpoint (`Qwen/Qwen2.5-Coder-14B-Instruct`, `bfloat16`, `48` layers, $d = 5120$) so `RCG` nodes exchange continuous latent states directly via per-node learned translators and multi-layer KV-prefix projections without round-tripping through English prose.
2. **Graph-Bounded Continuous Plasticity & Non-Destructive Detangling:** Place fast, always-on continuous learning inside the sparse active `RCG` node translators and directional connectors first (`learning_rate_i` scaled by `1 - inertia_i`). Sequence any `14B` cortex detangling strictly into three non-destructive phases: (a) read-only activation tracing mapping `RCG` concepts across `14B` internals, (b) analytical SVD subspace decomposition of activation covariance and per-branch Jacobian cross-terms before gradient updates, and (c) cloning target upper-layer sub-structures into a shadow copy $f_{\text{detangled}}(x)$ alpha-blended via $(1 - \alpha) f_{\text{orig}}(x) + \alpha f_{\text{detangled}}(x)$ ($\alpha: 0 \to 1$) under `MindsEye` canary checks so existing `RCG` translators never jump or break.
3. **Smooth Certainty Continuum & Sacred Bedrock (`Rung 0`):** Treat `Rung 0`..`Rung 3` strictly as human shorthand for priority bands over a single smooth, strictly monotonic differentiable continuum $f(u) = u - \frac{\alpha}{2\pi N}\sin(2\pi N u)$ ($0 \le \alpha < 1$, $f'(u) = 1 - \alpha\cos(2\pi N u) \ge 1 - \alpha > 0$), forming $N$ soft plateau terraces with gentle restoring curvature and non-vanishing gradient ramps while sampling continuous stiffness weights cleanly in the solver. Verified `M4` Laboratory and `mechanical_frame_solver.py` `(input -> output)` observations remain sacred (`Rung 0`); contradictions peel `Rung 3` working guesses first, relax `Rung 2` over-trimmed structural boxes second, and escalate `Rung 1` specification readings only when `Rung 0 + Rung 1` alone are unsatisfiable.
4. **Compact Hierarchical Clone Diffing:** Factor deviating specialist clones hierarchically above the shared `14B` base by extracting shared super-module low-rank bases via SVD across `co-node` specialist deltas plus sparse residual delta trees ($\Theta_{\text{base}} + \Delta_{\text{module}} + \delta_{\text{sub\_specialist}}$), keeping dozens of specialist clones compact in VRAM and on disk.
5. **Lexical & Compute Discipline:** Enforce strict PlanPlan terminology (`super_node`, `node`, `sub_node`, `co-node`, `upstream_premises`, `downstream_dependents` only) and zero heavy compute on the host laptop (Colab A100 GPU for tensor forward/backward passes; Cloud Tower `tower-submit` containers for deterministic solver and `pytest` verification).
