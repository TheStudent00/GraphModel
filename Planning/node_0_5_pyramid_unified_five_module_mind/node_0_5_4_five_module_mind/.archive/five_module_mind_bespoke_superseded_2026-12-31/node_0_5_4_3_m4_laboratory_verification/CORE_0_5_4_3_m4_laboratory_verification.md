---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: m4_laboratory_verification
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_3_m4_laboratory_verification/CORE_0_5_4_3_m4_laboratory_verification.md
super_node:
    name: five_module_mind
    path: ../CORE_0_5_4_five_module_mind.md
sub_nodes:
    - name: M4LaboratoryVerificationModule
      path: node_0_5_4_3_0_M4LaboratoryVerificationModule/CORE_0_5_4_3_0_M4LaboratoryVerificationModule.md
---

# CORE 0_5_4_3 — m4_laboratory_verification

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [five_module_mind](../CORE_0_5_4_five_module_mind.md)

## sub_nodes

- [M4LaboratoryVerificationModule](node_0_5_4_3_0_M4LaboratoryVerificationModule/CORE_0_5_4_3_0_M4LaboratoryVerificationModule.md) — Zero-LLM `M4` Laboratory verification module wrapping `[0_5_3_0]` (`code_runner`), `[0_5_3_1]` (`mechanical_solvers`), `[0_5_3_2]` (`blame_and_verdict`), and `[0_5_0_4]` (`belief_revision`).

## definition

Strictly zero-LLM `M4` Laboratory verification module (`Research/pyramid_graph_model/mind/m4_laboratory_verification.py`; compat `per_node_lab_verifier.py`). Dereferences `laboratory_liaison` `RCGReferenceEnvelope` packets (`[0_5_4_1_2]`) in `O(1)`, drives `[0_5_3]` (`code_runner`, `mechanical_solvers`, `blame_and_verdict`) and `[0_5_0_4]` (`belief_revision`) with `m4_llm_calls == 0`, preserves `CONFLICT_FLAGGED_M3B_VS_M3C` honestly, and returns strictly `@rcg/...` verdict and blame refs.

## m4_module_invariants

1. **Strictly Zero-LLM Enforcement (`m4_llm_calls == 0`):** Issues zero `generate()` or `mix_batch()` calls; test authoring belongs solely to `M3C` (`[0_5_4_2_2]`) and diagnosis/rewriting belongs solely to `M3A`/`M3B`.
2. **Strict Reference-Only Hub Contract (`Dereference-on-Read` & `Write-Before-Send`):** Receives strictly an `RCGReferenceEnvelope` (validated by `assert_reference_only_envelope`) from `laboratory_liaison` (`[0_5_4_1_2]`) pointing to candidate code, `M3C` `IO_CASES`, ratified `@rcg/plan/<nid>` metadata (`oop_owner_class`, `oop_method_name`), and `M1` `@rcg/input_analysis/data/*` refs; dereferences in `O(1)` via `[0_5_0_0]`; forwards `oop_owner_class` and `oop_method_name` into `execute_behavioral_cases` / `build_isolated_runner_script` (`[0_5_3_0]`) so `M4` binds explicitly to the declared owning class (resolving shared method names across classes and prefix-stripped method names), supports `owner_class`/`init_args`/`init_kwargs` stateful class instantiation in `IO_CASES`, and retains `_SelfProxy` scoped to `oop_owner_class` strictly as a stateless fallback; delegates solver probing (`[0_5_3_1]`), `Rung 0` stamping & `structural-only` / `blames_sub_node` classification (`[0_5_3_2]`), and `StratifiedMaxSAT` / falsification archiving (`[0_5_0_4]`); and returns strictly `@rcg/...` verdict and blame references via `RCGReferenceEnvelope`.
3. **Conflict Integrity:** Preserves unresolved `CONFLICT_FLAGGED_M3B_VS_M3C` nodes/edges in `ActiveRCGCircuit` and surfaces them transparently by `@rcg/...` ID without downgrading or discarding failing checks.

## co_node_boundaries

- **Upstream Premises:** `RCGReferenceEnvelope` dispatches from `laboratory_liaison` (`[0_5_4_1_2]`).
- **Co-Nodes:** Delegates empirical execution and blame classification to `laboratory` (`[0_5_3]`) and belief revision to `belief_revision` (`[0_5_0_4]`).
- **Downstream Dependents:** Returns sacred `Rung 0`, `structural-only`, `StratifiedMaxSAT`, and `blames_sub_node` `@rcg/...` refs consumed by `M2`, `M3B`, and `M5`.

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner
    name: code_runner
    contract: "execute_behavioral_cases / run_structural_gates / capture_execution_traceback"
    description: "Executes isolated node and assembled module checks in subprocess sandboxes."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: "VerdictAndBlameRouter / classify_structural_vs_behavioral_tier"
    description: "Stamps Rung 0 observations, structural-only caps, and blames_sub_node edges."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
    name: belief_revision
    contract: "revise_stratified_beliefs / record_m3b_vs_m3c_conflict"
    description: "Runs StratifiedMaxSAT and archives falsification witnesses in [0_5_0]."
sub_nodes:
  - M4LaboratoryVerificationModule
```

Phase B target: `Research/pyramid_graph_model/mind/m4_laboratory_verification.py` (compat: `Research/pyramid_graph_model/per_node_lab_verifier.py`).
