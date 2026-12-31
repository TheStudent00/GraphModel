---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.stamp_rung0_observation
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: stamp_rung0_observation
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_2_blame_and_verdict/node_0_5_3_2_4_VerdictAndBlameRouter/node_0_5_3_2_4_0_stamp_rung0_observation/CORE_0_5_3_2_4_0_stamp_rung0_observation.md
super_node:
    name: VerdictAndBlameRouter
    path: ../CORE_0_5_3_2_4_VerdictAndBlameRouter.md
sub_nodes: []
---

# CORE 0_5_3_2_4_0 — stamp_rung0_observation

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.stamp_rung0_observation
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [VerdictAndBlameRouter](../CORE_0_5_3_2_4_VerdictAndBlameRouter.md)

## sub_nodes

*(none yet)*

## definition

Zero-LLM method on `VerdictAndBlameRouter` (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) that commits verified empirical `(input -> output / exception)` observation nodes (`@rcg/lab/observation/<node_id>/r<round_idx>`) into `TwoRCGBridge` (`[0_5_0_0]`) and `ActiveRCGCircuit` (`[0_5_0_2]`) at sacred `Rung 0` (`DIRECT=1.00`, strictly isolated from advisory `M3A` diagnoses at `DIRECT=0.30`). Classifies structural vs. behavioral tiers (`[0_5_3_2_2]`), evaluates the stepping-sine continuum (`[0_5_0_3]`), runs `StratifiedMaxSAT` or host continuum fallback belief revision (`[0_5_0_4]`) on empirical refutation, writes a `ProposeGlobalUpdate` artifact (`@rcg/lab/proposal/<node_id>/r<round_idx>`), and returns strictly `@rcg/...` references (`m4_llm_calls == 0`).

## rcg_reads_and_writes

- **Reads:** Reads existing `WarmHeader` certainty (`u_raw`) for `node_id` or `node::<symbol_name>` and bridge continuum settings (`alpha`, `num_rungs`) from `[0_5_0_0]` / `[0_5_0_2]`.
- **Writes:** Writes observation node `@rcg/lab/observation/<node_id>/r<round_idx>` (tagged with `direct_weight`, `rung=0` for empirical truth/refutation, `(input -> output / exception)` witness trace, and `certainty_tier`), updates `WarmHeader` certainty, persists `ProposeGlobalUpdate` at `@rcg/lab/proposal/<node_id>/r<round_idx>`, and records `observation_of` / `proposal_for` edges in `ActiveRCGCircuit` (`[0_5_0_2]`).

## algorithm_and_logic

1. Signature: `stamp_rung0_observation(self, *, node_id: str, symbol_name: str, passed: bool, round_idx: int, report: str, behavioral_cases_executed: int = 0, solver_proven: bool = False, is_exception_class: bool = False, verified_shield_active: bool = False, stage_reached: str = "", witnesses: Sequence[Dict[str, Any]] = (), callable_profiles: Sequence[Dict[str, Any]] = (), negative_constraints: Sequence[Dict[str, Any]] = (), winning_solver: str = "", pool_passed: int = 0, pool_total: int = 0) -> Dict[str, Any]`.
2. Look up prior `WarmHeader` certainty `u_raw` (defaulting to `0.92` if `passed` else `0.35`) and compute `u_cont = compute_stepping_sine_continuum(u_raw, alpha=eff_alpha, num_rungs=eff_rungs)` via `[0_5_0_3]`.
3. Call `classify_structural_vs_behavioral_tier(...)` (`[0_5_3_2_2]`) to obtain `certainty_tier`, `structural_only`, `certainty_u`, `direct_weight` (`1.00` for behavioral/refutation, `0.50` for `structural_only`), and `behavioral_verification_pending_at_super_node`.
4. Stamp `@rcg/lab/observation/<node_id>/r<round_idx>` into `TwoRCGBridge` (`[0_5_0_0]`) and `ActiveRCGCircuit` (`[0_5_0_2]`) with `direct_weight=tier["direct_weight"]`, explicit `(input -> output / exception)` witness tuples, and `advisory_source=False` (strictly distinct from `M3A` advisory `DIRECT=0.30`).
5. Construct belief atoms (excluding any exception-class symbols identified by `[0_5_3_2_1]`); when `not passed` (empirical refutation), invoke `belief_revision.revise_stratified_beliefs` (`[0_5_0_4]`, `StratifiedMaxSAT` via Z3 when available, or deterministic `host_continuum_fallback` ranking continuous stiffness weights along `compute_stepping_sine_continuum` when Z3 is unavailable) so sacred `Rung 0` observations remain un-retracted while contradicted lower-rung assumptions peel first.
6. Build `ProposeGlobalUpdate` payload (`source_module="laboratory"`, `target_aor="rcg_global"`, `verified=passed`, `certainty_u`, `structural_only`, `solver_proven`, `winning_solver`, `pool_passed`, `pool_total`), write it to `@rcg/lab/proposal/<node_id>/r<round_idx>` inside `[0_5_0]`, and return `{"observation_ref": obs_ref, "proposal_ref": prop_ref, "tier": tier, "belief_revision": belief_rev, "propose_global_update": proposal, "m4_llm_calls": 0}`.

## edge_cases_and_invariants

- **Sacred `Rung 0` vs. Advisory `M3A` Isolation:** Empirical observations always stamp `direct_weight=1.00` (for `behavioral_proven` and `behavioral_failed`) and never share the `DIRECT=0.30` advisory band reserved for `M3A` structural diagnoses.
- **Z3-Optional Deterministic Fallback:** If `z3` is absent in the runtime environment, `stamp_rung0_observation` computes continuous stiffness weights deterministically (`mode="host_continuum_fallback"`) without failing or calling any LLM.
- **Structural-Only Safeguard:** When `tier["certainty_tier"] == "structural_only"`, `stamp_rung0_observation` stamps `structural_only=True` and `behavioral_verification_pending_at_super_node=True` into the observation node so `certainty` (`[0_5_0_3]`) never promotes it to `>= 0.85`.
- **Write-Before-Send Guarantee:** Both `@rcg/lab/observation/...` and `@rcg/lab/proposal/...` MUST exist in `ActiveRCGCircuit` before returning references.

## co_node_boundaries

- **Upstream Premises:** Consumes `code_runner` (`[0_5_3_0]`) and `mechanical_solvers` (`[0_5_3_1]`) results plus `classify_structural_vs_behavioral_tier` (`[0_5_3_2_2]`).
- **Co-Nodes:** Invokes `compute_stepping_sine_continuum` (`[0_5_0_3]`) and `revise_stratified_beliefs` (`[0_5_0_4]`); writes into `TwoRCGBridge` (`[0_5_0_0]`) and `ActiveRCGCircuit` (`[0_5_0_2]`).
- **Downstream Dependents:** Supplies committed `verdict_rcg_ref` and `belief_revision` metadata for `LabVerdict` (`[0_5_3_2_0]`) and `route_implicated_subnode_blame` (`[0_5_3_2_4_1]`).

## design

```yaml
inputs:
  - name: node_id
    type: str
    kw_only: true
    kind: kw_only
    description: Canonical node identifier receiving the observation stamp.
  - name: symbol_name
    type: str
    kw_only: true
    kind: kw_only
    description: Target Python symbol name under verification.
  - name: passed
    type: bool
    kw_only: true
    kind: kw_only
    description: Deterministic pass/fail outcome.
  - name: round_idx
    type: int
    kw_only: true
    kind: kw_only
    description: Verification round index used in deterministic @rcg/... URI formation.
  - name: report
    type: str
    kw_only: true
    kind: kw_only
    description: Verification summary and bounded witness report.
  - name: behavioral_cases_executed
    type: int
    default: 0
    kw_only: true
    kind: kw_only
    description: Number of behavioral IO_CASES or worked examples executed.
  - name: solver_proven
    type: bool
    default: false
    kw_only: true
    kind: kw_only
    description: True when mechanical_solvers proved correctness.
  - name: is_exception_class
    type: bool
    default: false
    kw_only: true
    kind: kw_only
    description: True when symbol_name was classified as an exception class by [0_5_3_2_1].
  - name: verified_shield_active
    type: bool
    default: false
    kw_only: true
    kind: kw_only
    description: True when a verified-node shield applies.
  - name: stage_reached
    type: str
    default: ""
    kw_only: true
    kind: kw_only
    description: Stage label from code_runner.
  - name: witnesses
    type: Sequence[Dict[str, Any]]
    default: ()
    kw_only: true
    kind: kw_only
    description: Extracted (input -> output / exception) witness records.
  - name: callable_profiles
    type: Sequence[Dict[str, Any]]
    default: ()
    kw_only: true
    kind: kw_only
    description: Structured callable profile dicts.
  - name: negative_constraints
    type: Sequence[Dict[str, Any]]
    default: ()
    kw_only: true
    kind: kw_only
    description: Negative constraint dicts surfaced on failure.
  - name: winning_solver
    type: str
    default: ""
    kw_only: true
    kind: kw_only
    description: Winning solver identifier when solver_proven is True.
  - name: pool_passed
    type: int
    default: 0
    kw_only: true
    kind: kw_only
    description: Passing test count across the verification pool.
  - name: pool_total
    type: int
    default: 0
    kw_only: true
    kind: kw_only
    description: Total test count across the verification pool.
outputs:
  name: stamped_refs
  type: Dict[str, Any]
  description: Dictionary containing observation_ref (@rcg/lab/observation/...), proposal_ref (@rcg/lab/proposal/...), tier, belief_revision, propose_global_update, and m4_llm_calls=0.
raises:
  - type: RuntimeError
    description: Raised if ActiveRCGCircuit or TwoRCGBridge persistence fails before reference emission.
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
    name: certainty
    contract: compute_stepping_sine_continuum
    description: Evaluates u_cont for tier classification and fallback stiffness weights.
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
    name: belief_revision
    contract: revise_stratified_beliefs
    description: Runs StratifiedMaxSAT or host continuum fallback on empirical refutation.
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.classify_structural_vs_behavioral_tier
    name: classify_structural_vs_behavioral_tier
    contract: classify_structural_vs_behavioral_tier
    description: Assigns certainty_tier, structural_only, certainty_u, and direct_weight.
```

Phase B target: `Research/pyramid_graph_model/laboratory/blame_and_verdict.py` (compat: `Research/pyramid_graph_model/per_node_lab_verifier.py`).
