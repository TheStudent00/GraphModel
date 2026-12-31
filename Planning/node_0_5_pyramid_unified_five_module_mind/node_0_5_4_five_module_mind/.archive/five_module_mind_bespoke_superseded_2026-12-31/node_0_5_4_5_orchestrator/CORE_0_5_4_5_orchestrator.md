---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: orchestrator
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_5_orchestrator/CORE_0_5_4_5_orchestrator.md
super_node:
    name: five_module_mind
    path: ../CORE_0_5_4_five_module_mind.md
sub_nodes:
    - name: FiveModulePyramidMind
      path: node_0_5_4_5_0_FiveModulePyramidMind/CORE_0_5_4_5_0_FiveModulePyramidMind.md
    - name: grade_post_hoc_held_out
      path: node_0_5_4_5_1_grade_post_hoc_held_out/CORE_0_5_4_5_1_grade_post_hoc_held_out.md
---

# CORE 0_5_4_5 — orchestrator

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [five_module_mind](../CORE_0_5_4_five_module_mind.md)

## sub_nodes

- [FiveModulePyramidMind](node_0_5_4_5_0_FiveModulePyramidMind/CORE_0_5_4_5_0_FiveModulePyramidMind.md) — Unified 5-Module Cognitive Architecture class (`M1`..`M5`) wiring `TwoRCGBridge` (`[0_5_0_0]`), `M1InputAnalysisModule` (`[0_5_4_0]`), `M2OperationsCoordinatingModule` (`[0_5_4_1]`), `M3ATwoPassOntologyPyramid` (`[0_5_4_2_0]`), `M3BTodoDepthPyramid` (`[0_5_4_2_1]`), `M3CTestAuthorPyramid` (`[0_5_4_2_2]`), `M4LaboratoryVerificationModule` (`[0_5_4_3_0]`), and `M5FinalDeliveryModule` (`[0_5_4_4_0]`) into a checkpointed, reference-only star/hub loop.
- [grade_post_hoc_held_out](node_0_5_4_5_1_grade_post_hoc_held_out/CORE_0_5_4_5_1_grade_post_hoc_held_out.md) — Strictly post-hoc Cloud Tower (`tower-submit`) held-out grading bridge invoked ONLY after `M5` exit-door delivery finishes, grading delivered code against held-out benchmarks with zero task leakage into the mind and formatting the locked 6-column Markdown scoreboard (`Run | N | Pass % | Full | Part | Zero`) alongside exact GPU hardware and quantization precision metadata.

## definition

Top-level `M1..M5` Five-Module Pyramid Mind orchestrator (`Research/pyramid_graph_model/mind/orchestrator.py`; compat `five_module_pyramid_mind.py`). Orchestrates the **star/hub topology centered on `[0_5_0]` (`reflective_call_graph`)**, where every module (`M1`..`M5`) reads from and writes back into the living Active `RCG` under strict reference-only `RCGReferenceEnvelope` handoffs (`[0_5_1]`), executing `M1` ingestion, `M2` wave coordination, `M3A` ontology planning, bottom-up Stage-4 per-node ratification waves (`M3B -> M3A -> M3C -> M4`), and `M5` delivery with every-major-step checkpointing and raw stage audits.

## contracts_and_invariants

1. **Star/Hub Active `RCG` Topology, Write-Before-Send & Reference-Only Messaging:** Orchestrates `M1`, `M2`, `M3A`, `M3B`, `M3C`, `M4`, and `M5` around `[0_5_0]` (`reflective_call_graph`). Every module obeys Write-Before-Send, transmits strictly `RCGReferenceEnvelope` `@rcg/...` refs validated by `assert_reference_only_envelope` (`[0_5_1_1]`) across every inter-module and `M2` liaison handoff (zero raw side-channel payloads, with only `M1` entry and `M5` exit as outer-door exceptions), and resolves refs in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`).
2. **Stage-4 Per-Node Ratification Loop (`M3B -> M3A -> M3C -> M4`):** In each bottom-up wave (`__init__` ahead of instance methods on the same `oop_owner_class`), `M3B` writes candidate code to `@rcg/code/node/<slug>` -> sends a strict `RCGReferenceEnvelope` to `M3A` -> `M3A` updates `@rcg/plan/<nid>` in place in the Active `RCG` (preserving any `prompt_locked_signature`) -> sends a strict `RCGReferenceEnvelope` carrying updated `@rcg/plan/<nid>` to `M3C` (without feeding `M3B`'s raw logic body into test generation) -> `M4` verifies via explicit ratified `oop_owner_class` / `oop_method_name`, and subsequent waves receive ratified lower-wave interfaces.
3. **Honest Zero-Leak Execution:** `mind.run(...)` executes strictly with `node_checks_map={}` and `root_checks_fn=None` (zero held-out tests or task-specific hints anywhere inside engine modules). All held-out grading executes strictly post-hoc on Cloud Tower after `M5` assembly finishes.
4. **Every-Major-Step Stage Checkpointing & Mid-Flow Resumption:** Persists complete inspectable raw artifacts and Active `RCG` snapshots at every boundary (`stage_01_m1`, `stage_02_m2`, `stage_03a_m3a_pass1`, `stage_03b_m3a_pass2`, `stage_04_wave_*`, `stage_05_m5`) alongside `RCG 2` KV snapshots and `vault/gen_cache.json` so any run can be audited or resumed cleanly across Colab tunnel renewals.
5. **Mandatory Raw Intermediate `RCG`, Envelope-Transcript & Stage-Output Quality Audit Gates:** Never rely on pass/fail counters alone. At every stage boundary, `audit_stage_intermediate_artifacts` verifies `stage_messages.json` / `stage_messages_transcript.md` passes `assert_reference_only_envelope` and inspects raw Active `RCG` state and raw stage outputs across `M1`..`M5`.
6. **Compute & Reporting Discipline:** Frozen `Qwen/Qwen2.5-Coder-14B-Instruct` runs exclusively on Colab GPU (explicitly reporting hardware and precision, e.g., `bfloat16` vs. `4bit-nf4-bfloat16`), deterministic test/grading suites run exclusively on Cloud Tower (`tower-submit`), and every benchmark reports the locked 6-column Markdown table (`Run | N | Pass % | Full | Part | Zero`).

## co_node_boundaries

- **Upstream Premises:** External task specification entered into `m1_input_analysis` (`[0_5_4_0]`) and optional prior `RCG 1`/`RCG 2` state.
- **Co-Nodes:** Coordinates `[0_5_0]` (`reflective_call_graph`), `[0_5_1]` (`communication_protocol`), `[0_5_2]` (`module_architecture`), `[0_5_3]` (`laboratory`), and `[0_5_4_0]`..`[0_5_4_4]` (`M1`..`M5`).
- **Downstream Dependents:** Produces checkpointed run directories, audited stage artifacts, `RCG 1` archives, and post-hoc Cloud Tower scoreboards.

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph
    name: reflective_call_graph
    contract: "TwoRCGBridge / ActiveRCGCircuit"
    description: "Central Active RCG hub shared across all M1..M5 waves."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol
    name: communication_protocol
    contract: "RCGReferenceEnvelope / assert_reference_only_envelope"
    description: "Governs every inter-module handoff inside the orchestrator loop."
sub_nodes:
  - FiveModulePyramidMind
  - grade_post_hoc_held_out
```

Phase B target: `Research/pyramid_graph_model/mind/orchestrator.py` (compat: `Research/pyramid_graph_model/five_module_pyramid_mind.py`).
