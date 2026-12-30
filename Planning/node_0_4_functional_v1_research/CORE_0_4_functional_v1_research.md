---
id: graph_model.functional_v1_research
level: 1
status: draft
settled_by: project-lead
supersedes: null
designation: code (package)
node:
    name: functional_v1_research
    path: Planning/node_0_4_functional_v1_research/CORE_0_4_functional_v1_research.md
super_node:
    name: graph_model
    path: ../CORE_0.md
sub_nodes:
    - name: latent_vault
      designation: code (module)
      in_file: true
    - name: epistemic_rcg_adapter
      designation: code (module)
      in_file: true
    - name: solver_bridge
      designation: code (module)
      in_file: true
    - name: v1_orchestrator
      designation: code (module)
      in_file: true
    - name: colab_kv_gain_hook
      designation: code (module)
      in_file: true
    - name: abundant_verifier
      designation: code (module)
      in_file: true
---

# CORE 0_4 — functional_v1_research

## metadata

- **id:** graph_model.functional_v1_research
- **level:** 1
- **status:** draft
- **designation:** code (package)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [graph_model](../CORE_0.md)

## sub_nodes

- latent_vault — code (module) *(has_core: false)*
- epistemic_rcg_adapter — code (module) *(has_core: false)*
- solver_bridge — code (module) *(has_core: false)*
- v1_orchestrator — code (module) *(has_core: false)*
- colab_kv_gain_hook — code (module) *(has_core: false)*
- abundant_verifier — code (module) *(has_core: false)*

## definition

Non-displacing Functional v1 research implementation under `Research/functional_v1/` coupling the Two-Tier Node Vault (`WarmHeader` + SHA-256 cached `DeepStackEntry` KV store), smooth tri-coupled certainty gating (`Rung 0`..`Rung 3` with sacred `Rung 0` observation `co-node` separation and Copy-on-Write node differentiation), native 4D additive log-gain KV attention masking on Colab A100 (`colab_kv_gain_hook.py`), cached Z3/MITM `FrameBlueprint` solving (`SolverCoNodeBridge`), general recursive abundant verification with on-demand differential probing and static termination analysis (`abundant_verifier.py`), and auditable closed-loop CEGIS execution (`FunctionalV1Orchestrator`, `run_single_task_audit.py`, `run_handful_audit.py`, `run_sweep_v1_4.py`) against `Qwen/Qwen2.5-Coder-14B-Instruct` on Colab A100 and Cloud Tower.

## module_architecture

1. **`latent_vault.py` (`TwoTierLatentVault`):** Separates compact RAM/JSON `WarmHeader` routing descriptors (`key_sig64`, `certainty_u`, `certainty_f`, `rung_band`, `mismatch_tension`, `translator_archetype`, `differentiated`) from append-only `DeepStackEntry` KV-latent records and `kv_snapshots/` on disk. Checks `content_cache` by `(model_id, node_id, entry_kind, canonical_text)` SHA-256 before any backend call, ingests Python ASTs into single-`super_node` trees with typed `co-node` edges, and runs `coarse_to_fine_pyramid_zoom` to hydrate deep KV entries only for surviving beam nodes.
2. **`epistemic_rcg_adapter.py` (`EpistemicRCGAdapter`):** Computes the monotonic stepping continuum $f(u) = u - \frac{\alpha}{2\pi N}\sin(2\pi N u)$ and `TriCoupledState` (`inertia`, `plasticity_shield`, `attention_gain`), enforces PlanPlan lexical purity via `rcg_epistemic_engine.assert_lexical_purity`, shields `verified_rung0` entries from lower-certainty downgrades or falsification, promotes `shared_code_archetype` to `private_adapter::<node_id>` via Copy-on-Write only after persistent mismatch tension, mints compact `Rung 1` negative-constraint `co-node`s (`record_negative_constraint_co_node`, `neg::*`, `certainty_u=0.88`) alongside excluded falsified drafts, and builds `Certainty-Gated KV Injection` plans (`ordered_latent_ids`, `ordered_gains`, `per_handle_gains`, `native_server_gain_supported`).
3. **`colab_kv_gain_hook.py` (`build_4d_log_gain_mask`, `install_attention_gain_hook`, `verify_live_attention_gain_hook`):** Non-displacing hot-update hook for live Colab A100 `LosslessKVLatentServerEngine` adding exact 4D additive log-gain causal masks `(1, 1, q_len, total_kv_len)` across per-slice text and `thought_vecs` spans at prefill and every autoregressive decode step (`attention_gain_v1: true`, `native_server_gain_supported: true`). Verified neutral `gain=1.0` bfloat16 invariance and `7.25 nat` (`> 1,400x`) bidirectional log-odds steering on fixed `[A, B]` slice order under moderate `(2.0 vs 0.2)` gains.
4. **`solver_bridge.py` (`SolverCoNodeBridge`):** Provides SHA-256 cached `planplan_seam_splitter` monolith analysis/hoisting and `mechanical_frame_solver` synthesis on Cloud Tower using base64-framed JSON transport (`extract_framed_json`, eliminating noisy-stdout decode errors): (a) universal callable library (`_general_op_library`, `make_callable_frame_op` with grounded Z3 `Uninterpreted Function` observed I/O tables, and tight 1-hop `extract_one_hop_helper_ops` surfacing adjacent helper functions, constants, and compiled regex patterns); (b) Stage A1 generic `Rung 0` output-template & primitive-column analyzer (`analyze_output_templates`, `synthesize_from_rung0_templates`) paired with Occam's Razor stratified solving (`solve_primitive_seam_stratified`: `Stratum 1a` `k=1` $\to$ `Stratum 1b` `k=2` $\to$ `Stratum 1c` `k=3` nominated/power-of-2 bitwise closure $\to$ `Stratum 2a` `k=3` piecewise `if_else_int` $\to$ `Stratum 2b` bitwise-capable two-branch partition factoring), Active Disambiguation bisection over Z3 `distinguishing_witness` $x^*$, and a fresh-witness sanity gate (`REJECTED_BY_WITNESS_SANITY`); (c) Stage A2 structured & 1-hop helper `OBSERVATIONAL_MITM` synthesis (`synthesize_structured_from_rung0`) with inferred typed container ops and conjunctive boolean synthesis; and (d) Stage B multi-seam LLM blueprint synthesis (`solve_llm_seam_blueprint`, `summarize_unsat_blame`) updating target RCG nodes deterministically (`UNIQUE`/`DISAMBIGUATED` pins sacred `Rung 0`; `AMBIGUOUS` flags `needs_active_disambiguation`; `UNSAT` logs `unsat_core` blame without disturbing `verified_rung0` entries).
5. **`abundant_verifier.py`:** General recursive arbitrary-Python-structure mutator (`500`–`1,000+` verified cases cached by SHA-256 on Cloud Tower against real `/oss` gold code, strictly asserted `100%` disjoint from locked unseen held-out splits), on-demand differential fuzz probes triggered upon cached-pool pass, static AST termination/loop analysis with generous per-case timeout fallback for opaque iterative/recursive code, safe float/exception/container/custom-object comparison, and tight 1-hop module symbol extraction (constants, compiled regexes, and helpers).
6. **`v1_orchestrator.py`, `run_single_task_audit.py`, `run_handful_audit.py`, & `run_sweep_v1_4.py` (`FunctionalV1Orchestrator`, `GatedColabLatentClient`):** Assembles each task's RCG subgraph with separated sacred `obs::<fn_id>::*` `Rung 0` observation `co-node`s and compact `neg::<fn_id>::*` `Rung 1` negative-constraint `co-node`s, runs coarse-to-fine zoom, native certainty-gated KV generation with SHA-256 `gen_cache.json` caching, package-aware `/oss` Cloud Tower verification, a three-tier **Small-Solver + Abundant-Verifier CEGIS loop** with resilient contrasting multi-counterexample feedback (uncurated contrast rather than fragile cherry-picking) and best-draft retention (ranked strictly on verifier-pool / working-set scores and AST simplicity with zero held-out leakage). Verified at `9/9` Cloud Tower module tests, `98%` unseen held-out on the 5-task v1.3 handful, and **`15.6%` $\to$ `52.0%`** unseen held-out (`0%` $\to$ `30.0%` full 100%-pass, `46.7%` at `>= 91%`) across 30 brand-new hardest vanilla 14B failures spanning 26 distinct open-source packages (`runs/sweep_v1_4_30/sweep_summary.json`).
