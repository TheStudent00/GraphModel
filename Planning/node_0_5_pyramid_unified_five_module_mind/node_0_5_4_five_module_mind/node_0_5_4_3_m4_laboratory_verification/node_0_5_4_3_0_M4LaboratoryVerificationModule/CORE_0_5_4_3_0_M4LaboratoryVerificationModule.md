---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: M4LaboratoryVerificationModule
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_3_m4_laboratory_verification/node_0_5_4_3_0_M4LaboratoryVerificationModule/CORE_0_5_4_3_0_M4LaboratoryVerificationModule.md
super_node:
    name: m4_laboratory_verification
    path: ../CORE_0_5_4_3_m4_laboratory_verification.md
sub_nodes:
    - name: verify_node_bottom_up
      path: node_0_5_4_3_0_0_verify_node_bottom_up/CORE_0_5_4_3_0_0_verify_node_bottom_up.md
    - name: verify_assembled_module
      path: node_0_5_4_3_0_1_verify_assembled_module/CORE_0_5_4_3_0_1_verify_assembled_module.md
---

# CORE 0_5_4_3_0 — M4LaboratoryVerificationModule

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m4_laboratory_verification](../CORE_0_5_4_3_m4_laboratory_verification.md)

## sub_nodes

- [verify_node_bottom_up](node_0_5_4_3_0_0_verify_node_bottom_up/CORE_0_5_4_3_0_0_verify_node_bottom_up.md) — Strictly zero-LLM (`m4_llm_calls == 0`) bottom-up per-node verification driver: dereferences an incoming `laboratory_liaison` `RCGReferenceEnvelope`, executes `code_runner` (`[0_5_3_0]`), probes `mechanical_solvers` (`[0_5_3_1]`), applies `blame_and_verdict` (`[0_5_3_2]`: sacred `Rung 0` stamping, `structural-only` `<0.70` certainty cap for untested helpers, `blames_sub_node` edges), invokes `belief_revision` (`[0_5_0_4]`: `StratifiedMaxSAT` plus falsification archiving and honest `CONFLICT_FLAGGED_M3B_VS_M3C` preservation), and returns strictly verdict/blame `@rcg/...` references via `RCGReferenceEnvelope`.
- [verify_assembled_module](node_0_5_4_3_0_1_verify_assembled_module/CORE_0_5_4_3_0_1_verify_assembled_module.md) — Strictly zero-LLM (`m4_llm_calls == 0`) integration verification across assembled bottom-up verified nodes: validates cross-node delegation contracts and required entrypoint symbols, records module-level `Rung 0` observations, blame edges, and `CONFLICT_FLAGGED_M3B_VS_M3C` artifacts in `[0_5_0]`, and returns a validated `RCGReferenceEnvelope` to `M2` (`operations_coordinating`).

## definition

Zero-LLM `M4` Laboratory verification module wrapping `[0_5_3_0]` (`code_runner`), `[0_5_3_1]` (`mechanical_solvers`), `[0_5_3_2]` (`blame_and_verdict`), and `[0_5_0_4]` (`belief_revision`). Enforces `MAX_ISOLATED_NODE_LINES` budgets (`20-40` line nodes, rejecting monolithic dumps), shields already-passing `Rung 0` nodes from destructive rewrites, emits `ProposeGlobalUpdate` proposals for `MindsEye` adjudication without mutating `M3A`/`M3B` internals directly, and guarantees `m4_llm_calls == 0`.

## class_state_and_contracts

- **Line-Budget Isolation:** Enforces `self.max_isolated_lines = min(MAX_ISOLATED_NODE_LINES, max(40, int(max_isolated_lines)))`; refuses monolithic verification whenever a non-exception node exceeds `max_isolated_lines + 15`.
- **Tool & Solver Wiring:** Binds `GeneralLabVerifier` (`[0_5_3_0]`), `M4LabToolset` (`[0_5_3_2]`), optional `enable_mechanical_leaf_solver: bool`, and `VerdictAndBlameRouter` (`[0_5_3_2_4]`). Holds zero references to `backend.generate` or `backend.mix_batch`.
- **Verified-Node Shield:** Preserves prior passing implementations whenever `prior_certainty_u >= 0.99` or the incoming failure report neither names `in <symbol>` nor `<symbol>(`.
- **Pure Proposal Boundary:** All global RCG updates are packaged as `ProposeGlobalUpdate` (`target_aor="rcg_global"`) written to `[0_5_0]` for `MindsEye` adjudication rather than mutating `M3A` or `M3B` directly.

## design

```yaml
inputs:
  - name: max_isolated_lines
    type: int
    default: "MAX_ISOLATED_NODE_LINES"
    description: "Per-node line cap enforcing isolated 20-40 line verification without monolithic dumps."
  - name: enable_mechanical_leaf_solver
    type: bool
    default: "True"
    kw_only: true
    description: "Enables zero-LLM 5-solver mechanical board synthesis on witness-backed leaf failures."
  - name: general_verifier
    type: Optional[GeneralLabVerifier]
    default: "None"
    kw_only: true
    description: "Optional preconfigured sandboxed behavioral test runner from [0_5_3_0]."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers
    name: mechanical_solvers
    contract: "solve_leaf_or_branch_with_mechanical_board"
    description: "Probes deterministic 5-solver board when WITNESS_TABLE_JSON witnesses are available."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: "TwoRCGBridge.dereference_rcg_refs"
    description: "Resolves candidate code, IO_CASES, and M1 data nodes in O(1) per hop."
sub_nodes:
  - verify_node_bottom_up
  - verify_assembled_module
```

Phase B target: `Research/pyramid_graph_model/mind/m4_laboratory_verification.py` (`M4LaboratoryVerificationModule`; compat `PerNodeLabVerifier`).
