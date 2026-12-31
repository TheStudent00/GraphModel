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
      designation: code (class)
      has_core: false
    - name: verify_node_bottom_up
      designation: code (method)
      has_core: false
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

- M4LaboratoryVerificationModule — code (class) *(has_core: false)*
- verify_node_bottom_up — code (method) *(has_core: false)*

## definition

Strictly zero-LLM `M4` Laboratory verification module (`Research/pyramid_graph_model/mind/m4_laboratory_verification.py`; compat `per_node_lab_verifier.py`). Dereferences `laboratory_liaison` `RCGReferenceEnvelope` packets (`[0_5_4_1_2]`) in `O(1)`, drives `[0_5_3]` (`code_runner`, `mechanical_solvers`, `blame_and_verdict`) and `[0_5_0_4]` (`belief_revision`) with `m4_llm_calls == 0`, preserves `CONFLICT_FLAGGED_M3B_VS_M3C` honestly, and returns strictly `@rcg/...` verdict and blame refs.

## m4_module_invariants

1. **Strictly Zero-LLM Enforcement (`m4_llm_calls == 0`):** Issues zero `generate()` or `mix_batch()` calls; test authoring belongs solely to `M3C` (`[0_5_4_2_2]`) and diagnosis/rewriting belongs solely to `M3A`/`M3B`.
2. **Strict Reference-Only Hub Contract (`Dereference-on-Read` & `Write-Before-Send`):** Receives strictly an `RCGReferenceEnvelope` (validated by `assert_reference_only_envelope`) from `laboratory_liaison` (`[0_5_4_1_2]`) pointing to candidate code, `M3C` `IO_CASES`, and `M1` `@rcg/input_analysis/data/*` refs; dereferences in `O(1)` via `[0_5_0_0]`; delegates execution (`[0_5_3_0]`), solver probing (`[0_5_3_1]`), `Rung 0` stamping & `structural-only` / `blames_sub_node` classification (`[0_5_3_2]`), and `StratifiedMaxSAT` / falsification archiving (`[0_5_0_4]`); and returns strictly `@rcg/...` verdict and blame references via `RCGReferenceEnvelope`.
3. **Conflict Integrity:** Preserves unresolved `CONFLICT_FLAGGED_M3B_VS_M3C` nodes/edges in `ActiveRCGCircuit` and surfaces them transparently by `@rcg/...` ID without downgrading or discarding failing checks.

## co_node_boundaries

- **Upstream Premises:** `RCGReferenceEnvelope` dispatches from `laboratory_liaison` (`[0_5_4_1_2]`).
- **Co-Nodes:** Delegates empirical execution and blame classification to `laboratory` (`[0_5_3]`) and belief revision to `belief_revision` (`[0_5_0_4]`).
- **Downstream Dependents:** Returns sacred `Rung 0`, `structural-only`, `StratifiedMaxSAT`, and `blames_sub_node` `@rcg/...` refs consumed by `M2`, `M3B`, and `M5`.

## design

```yaml
inline:
  M4LaboratoryVerificationModule:
    designation: code (class)
    description: "Zero-LLM M4 module binding RCGReferenceEnvelope dereferencing to laboratory runners, solver boards, belief revision, and blame routing."
  verify_node_bottom_up:
    designation: code (method)
    description: "Runs deterministic per-node verification bottom-up, stamps Rung 0 / structural-only verdicts and blames_sub_node edges, and returns @rcg/... refs."
```

Phase B target: `Research/pyramid_graph_model/mind/m4_laboratory_verification.py` (compat: `Research/pyramid_graph_model/per_node_lab_verifier.py`).
