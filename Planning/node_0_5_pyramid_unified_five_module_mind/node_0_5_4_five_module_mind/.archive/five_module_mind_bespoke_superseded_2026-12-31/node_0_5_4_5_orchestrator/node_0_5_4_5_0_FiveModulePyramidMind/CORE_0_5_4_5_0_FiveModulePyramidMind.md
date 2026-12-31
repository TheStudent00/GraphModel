---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: FiveModulePyramidMind
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_5_orchestrator/node_0_5_4_5_0_FiveModulePyramidMind/CORE_0_5_4_5_0_FiveModulePyramidMind.md
super_node:
    name: orchestrator
    path: ../CORE_0_5_4_5_orchestrator.md
sub_nodes:
    - name: run_five_module_pipeline
      path: node_0_5_4_5_0_0_run_five_module_pipeline/CORE_0_5_4_5_0_0_run_five_module_pipeline.md
    - name: checkpoint_and_resume_stage
      path: node_0_5_4_5_0_1_checkpoint_and_resume_stage/CORE_0_5_4_5_0_1_checkpoint_and_resume_stage.md
    - name: audit_stage_intermediate_artifacts
      path: node_0_5_4_5_0_2_audit_stage_intermediate_artifacts/CORE_0_5_4_5_0_2_audit_stage_intermediate_artifacts.md
---

# CORE 0_5_4_5_0 — FiveModulePyramidMind

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [orchestrator](../CORE_0_5_4_5_orchestrator.md)

## sub_nodes

- [run_five_module_pipeline](node_0_5_4_5_0_0_run_five_module_pipeline/CORE_0_5_4_5_0_0_run_five_module_pipeline.md) — Executes the star/hub `M1 -> M2 -> M3A -> bottom-up waves (M3B/M3C/M4) -> M5` cognitive pipeline centered on `[0_5_0]` under strict `RCGReferenceEnvelope` handoffs, enforcing `assert_zero_task_leaks()`, `node_checks_map={}`, and `root_checks_fn=None` for honest zero-leak runs with surgical `sub_node` repair and `M3A` sub-pyramid resplitting.
- [checkpoint_and_resume_stage](node_0_5_4_5_0_1_checkpoint_and_resume_stage/CORE_0_5_4_5_0_1_checkpoint_and_resume_stage.md) — Performs atomic stage checkpointing and mid-flow resumption across `stage_01_m1`, `stage_02_m2`, `stage_03a_m3a_pass1`, `stage_03b_m3a_pass2`, `stage_04_wave_*`, and `stage_05_m5`, persisting Active `RCG` snapshots, `vault/gen_cache.json`, and `RCG 2` KV manifests (`*_kv.json`) so long live GPU runs recover deterministically across Colab tunnel renewals without re-running completed stages.
- [audit_stage_intermediate_artifacts](node_0_5_4_5_0_2_audit_stage_intermediate_artifacts/CORE_0_5_4_5_0_2_audit_stage_intermediate_artifacts.md) — Deterministic raw-artifact and envelope-transcript auditor verifying every stage boundary (`M1` glossary/data purity, `M2` `@rcg/ops/*` + reference-only dispatches, `M3A` `received_context` + zero duplicate `co-node`s + merge pruning, `M3B` clean Round-0 code + zero `_step_k`/future imports, `M3C` direct `ActiveRCGCircuit` queries + conflict edges, `M4` `0` LLM calls + `structural-only` `<0.70`, `M5` `0` LLM calls + `0/0` `RCG 1` archive) alongside `assert_reference_only_envelope` across `stage_messages.json`.

## definition

Unified 5-Module Cognitive Architecture class (`M1`..`M5`) wiring `TwoRCGBridge` (`[0_5_0_0]`), `M1InputAnalysisModule` (`[0_5_4_0]`), `M2OperationsCoordinatingModule` (`[0_5_4_1]`), `M3ATwoPassOntologyPyramid` (`[0_5_4_2_0]`), `M3BTodoDepthPyramid` (`[0_5_4_2_1]`), `M3CTestAuthorPyramid` (`[0_5_4_2_2]`), `M4LaboratoryVerificationModule` (`[0_5_4_3_0]`), and `M5FinalDeliveryModule` (`[0_5_4_4_0]`) into a checkpointed, reference-only star/hub loop.

## class_state_and_contracts

- **Module Wiring:** Initializes default instances for `m1`, `m2` (`liaison_local_depth=0`), `m3a` (bound to `bridge.circuit` and `bridge`), `m3b`, `m3c`, `m4_lab` (`M4LabToolset`), `verifier` (`M4LaboratoryVerificationModule`), and `m5` (`M5FinalDeliveryModule`) when omitted by caller.
- **Bus & Telemetry Ownership:** Instantiates a fresh `MindLogisticsBus` per pipeline run, adjudicating `MindsEye` `ProposeGlobalUpdate` records via `Shared Memory Custodian` rules (rejecting `verify_and_clear` proposals from non-`M4`/`MindsEye` sources).
- **Zero Monolithic Debug:** Tracks `monolithic_debug_calls == 0` throughout every wave and assembled verification pass; all repairs target isolated `20-40` line nodes or implicated `sub_node`s.

## design

```yaml
inputs:
  - name: backend
    type: Any
    kw_only: true
    description: "48-layer latent backend (or MockLosslessLatentBackend in unit tests)."
  - name: bridge
    type: TwoRCGBridge
    kw_only: true
    description: "Central Active RCG hub bridge shared by all 5 modules."
  - name: m1
    type: Optional[M1InputAnalysisModule]
    default: "None"
    kw_only: true
    description: "Optional custom M1 input analysis module."
  - name: m2
    type: Optional[M2OperationsCoordinatingModule]
    default: "None"
    kw_only: true
    description: "Optional custom M2 operations coordinating module."
  - name: m3a
    type: Optional[M3ATwoPassOntologyPyramid]
    default: "None"
    kw_only: true
    description: "Optional custom M3A two-pass ontology planner."
  - name: m3b
    type: Optional[M3BTodoDepthPyramid]
    default: "None"
    kw_only: true
    description: "Optional custom M3B code builder and focal 3D debugger."
  - name: m3c
    type: Optional[M3CTestAuthorPyramid]
    default: "None"
    kw_only: true
    description: "Optional custom M3C test authoring engine."
  - name: m4_lab
    type: Optional[M4LabToolset]
    default: "None"
    kw_only: true
    description: "Optional deterministic M4LabToolset instance."
  - name: verifier
    type: Optional[M4LaboratoryVerificationModule]
    default: "None"
    kw_only: true
    description: "Optional M4 per-node and assembled verifier."
  - name: m5
    type: Optional[M5FinalDeliveryModule]
    default: "None"
    kw_only: true
    description: "Optional M5 final delivery packager."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: "TwoRCGBridge"
    description: "Shared Hub coordinating RCG 1 archive, RCG 2 vault, ActiveRCGCircuit, and MindsEye ledger."
sub_nodes:
  - run_five_module_pipeline
  - checkpoint_and_resume_stage
  - audit_stage_intermediate_artifacts
```

Phase B target: `Research/pyramid_graph_model/mind/orchestrator.py` (`FiveModulePyramidMind`).
