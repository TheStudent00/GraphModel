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
    - name: run_five_module_pipeline
      designation: code (method)
      has_core: false
    - name: checkpoint_and_resume_stage
      designation: code (method)
      has_core: false
    - name: audit_stage_intermediate_artifacts
      designation: code (method)
      has_core: false
    - name: grade_post_hoc_held_out
      designation: code (function)
      has_core: false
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

- run_five_module_pipeline — code (method) *(has_core: false)*
- checkpoint_and_resume_stage — code (method) *(has_core: false)*
- audit_stage_intermediate_artifacts — code (method) *(has_core: false)*
- grade_post_hoc_held_out — code (function) *(has_core: false)*

## definition

Top-level `M1..M5` Five-Module Pyramid Mind orchestrator (`Research/pyramid_graph_model/mind/orchestrator.py`; compat `five_module_pyramid_mind.py`). Orchestrates the **star/hub topology centered on `[0_5_0]` (`reflective_call_graph`)**, where every module (`M1`..`M5`) reads from and writes back into the living Active `RCG` under strict reference-only `RCGReferenceEnvelope` handoffs (`[0_5_1]`), executing `M1` ingestion, `M2` wave coordination, `M3A` ontology planning, bottom-up `M3B`/`M3C`/`M4` waves, and `M5` delivery with every-major-step checkpointing and raw stage audits.

## contracts_and_invariants

1. **Star/Hub Active `RCG` Topology, Write-Before-Send & Reference-Only Messaging:** Orchestrates `M1`, `M2`, `M3A`, `M3B`, `M3C`, `M4`, and `M5` around `[0_5_0]` (`reflective_call_graph`). Every module obeys Write-Before-Send, transmits strictly `RCGReferenceEnvelope` `@rcg/...` refs validated by `assert_reference_only_envelope` (`[0_5_1_1]`) across every inter-module and `M2` liaison handoff (zero raw side-channel payloads, with only `M1` entry and `M5` exit as outer-door exceptions), and resolves refs in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`).
2. **Honest Zero-Leak Execution:** `mind.run(...)` executes strictly with `node_checks_map={}` and `root_checks_fn=None` (zero held-out tests or task-specific hints anywhere inside engine modules). All held-out grading executes strictly post-hoc on Cloud Tower after `M5` assembly finishes.
3. **Every-Major-Step Stage Checkpointing & Mid-Flow Resumption:** Persists complete inspectable raw artifacts and Active `RCG` snapshots at every boundary (`stage_01_m1`, `stage_02_m2`, `stage_03a_m3a_pass1`, `stage_03b_m3a_pass2`, `stage_04_wave_*`, `stage_05_m5`) alongside `RCG 2` KV snapshots and `vault/gen_cache.json` so any run can be audited or resumed cleanly across Colab tunnel renewals.
4. **Mandatory Raw Intermediate `RCG`, Envelope-Transcript & Stage-Output Quality Audit Gates:** Never rely on pass/fail counters alone. At every stage boundary, `audit_stage_intermediate_artifacts` verifies `stage_messages.json` / `stage_messages_transcript.md` passes `assert_reference_only_envelope` and inspects raw Active `RCG` state and raw stage outputs:
   - `M1`: outer-door ingestion into clean glossary terms (zero harness metadata, intact multi-line colon definitions), concepts, isolated data artifacts, live `RCG 2` handles, and `RCGReferenceEnvelope` emission.
   - `M2`: `@rcg/ops/*` writes, typed `RCGConnector` edges, certainty-weighted routing (`[0_5_0_3]`), propagated `circuit.received_context`, and strictly reference-only liaison dispatches.
   - `M3A`: `circuit.received_context` consumption alongside raw Pass-1/Pass-2 YAML + settled plan (zero placeholders, zero duplicate/recursive `co-node`s, complete signatures, Pass-2 merge pruning).
   - `M3B`: `circuit.received_context` consumption and raw saved code per wave (`0` `_step_k`/`_cond_k` artifacts on Round 0, `0` future imports, strict helper scoping).
   - `M3C`: `circuit.received_context` consumption, direct `ActiveRCGCircuit` queries, explicit `M3B`-vs-`M3C` conflict edges, and raw `IO_CASES` spec fidelity.
   - `M4`: raw verdicts verifying `0` LLM calls, zero rubber-stamped behavioral helpers (`structural-only` `<0.70`), and `blames_sub_node` routing.
   - `M5`: zero-LLM settled-RCG compilation, strict `0/0` `PlanPlan` `RCG 1` emission, `@rcg/self/mind/*` telemetry write-back, and honest post-hoc Cloud Tower grading.
5. **Compute & Reporting Discipline:** Frozen `Qwen/Qwen2.5-Coder-14B-Instruct` runs exclusively on Colab GPU (explicitly reporting hardware and precision, e.g., `bfloat16` vs. `4bit-nf4-bfloat16`), deterministic test/grading suites run exclusively on Cloud Tower (`tower-submit`), and every benchmark reports the locked 6-column Markdown table (`Run | N | Pass % | Full | Part | Zero`).

## co_node_boundaries

- **Upstream Premises:** External task specification entered into `m1_input_analysis` (`[0_5_4_0]`) and optional prior `RCG 1`/`RCG 2` state.
- **Co-Nodes:** Coordinates `[0_5_0]` (`reflective_call_graph`), `[0_5_1]` (`communication_protocol`), `[0_5_2]` (`module_architecture`), `[0_5_3]` (`laboratory`), and `[0_5_4_0]`..`[0_5_4_4]` (`M1`..`M5`).
- **Downstream Dependents:** Produces checkpointed run directories, audited stage artifacts, `RCG 1` archives, and post-hoc Cloud Tower scoreboards.

## design

```yaml
inline:
  run_five_module_pipeline:
    designation: code (method)
    description: "Executes the star/hub M1 -> M2 -> M3A/M3B/M3C -> M4 -> M5 pipeline over strictly reference-only RCGReferenceEnvelope handoffs."
  checkpoint_and_resume_stage:
    designation: code (method)
    description: "Persists and resumes raw artifacts, gen_cache.json, and RCG 2 KV snapshots at every major pipeline stage boundary."
  audit_stage_intermediate_artifacts:
    designation: code (method)
    description: "Audits raw saved stage outputs, ActiveRCGCircuit state, and envelope transcripts at every boundary for leaks or silent fallbacks."
  grade_post_hoc_held_out:
    designation: code (function)
    description: "Grades final M5 deliverables post-hoc on Cloud Tower and formats the locked 6-column Markdown scoreboard."
```

Phase B target: `Research/pyramid_graph_model/mind/orchestrator.py` (compat: `Research/pyramid_graph_model/five_module_pyramid_mind.py`).
