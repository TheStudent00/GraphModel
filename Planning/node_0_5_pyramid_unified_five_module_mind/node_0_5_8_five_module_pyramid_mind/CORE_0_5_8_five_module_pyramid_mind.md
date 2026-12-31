---
id: graph_model.pyramid_unified_five_module_mind.five_module_pyramid_mind
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: five_module_pyramid_mind
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_8_five_module_pyramid_mind/CORE_0_5_8_five_module_pyramid_mind.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: run_five_module_pipeline
      designation: code (method)
      in_file: true
    - name: checkpoint_and_resume_stage
      designation: code (method)
      in_file: true
    - name: audit_stage_intermediate_artifacts
      designation: code (method)
      in_file: true
    - name: grade_post_hoc_held_out
      designation: code (function)
      in_file: true
---

# CORE 0_5_8 — five_module_pyramid_mind

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_pyramid_mind
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- run_five_module_pipeline — code (method) *(has_core: false)*
- checkpoint_and_resume_stage — code (method) *(has_core: false)*
- audit_stage_intermediate_artifacts — code (method) *(has_core: false)*
- grade_post_hoc_held_out — code (function) *(has_core: false)*

## definition

Top-level `M1..M5` Five-Module Pyramid Mind orchestrator (`Research/pyramid_graph_model/five_module_pyramid_mind.py`). Orchestrates a **star/hub topology centered on the Central Active RCG Hub (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`)**, where every module (`M1`, `M2`, `M3A`, `M3B`, `M3C`, `M4`, `M5`) reads from and writes back into the living Active RCG under **Strict Reference-Only RCG Message Passing** (`RCGReferenceEnvelope`, Write-Before-Send, `O(1)` `TwoRCGBridge.dereference_rcg_refs`, only the two outer-door exceptions at `M1` entry and `M5` exit, and `assert_reference_only_envelope` rejecting any raw side-channel payloads). Coordinates `M1` Input Analysis, `M2` Operations Coordinating & Liaisons, `M3A` Two-Pass Ontology Planning, bottom-up wave execution (`M3B` Code Building, `M3C` Test Authoring, zero-LLM `M4` Laboratory verification, on-escalation semantic compound-line simplification, AST-block 3D Repair Report diagnosis, and blamed `sub_node` repair), and zero-LLM `M5` Final Delivery with every-major-step stage checkpointing and mandatory raw intermediate RCG, envelope-transcript, and artifact quality auditing.

## contracts_and_invariants

1. **Star/Hub Active RCG Topology, Write-Before-Send & Reference-Only Messaging:** Orchestrates all modules (`M1`, `M2`, `M3A`, `M3B`, `M3C`, `M4`, `M5`) in a **star/hub topology centered on the Central Active RCG Hub (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`)**. Every module obeys Write-Before-Send (writing specs, data nodes, `@rcg/ops/*` state, plans, code, tests, conflicts, and verdicts into the Hub first), transmits strictly `RCGReferenceEnvelope` `@rcg/...` references validated by `assert_reference_only_envelope` (`[0_5_7]`) across every inter-module and `M2` liaison handoff (zero raw side-channel payloads, with only `M1` entry ingestion and `M5` exit deliverables as outer-door exceptions), and resolves refs in `O(1)` via `TwoRCGBridge.dereference_rcg_refs`.
2. **Honest Zero-Leak Execution:** `mind.run(...)` executes strictly with `node_checks_map={}` and `root_checks_fn=None` (zero held-out tests or task-specific hints anywhere inside engine modules). All held-out grading executes strictly post-hoc on Cloud Tower after `M5` assembly finishes.
3. **Every-Major-Step Stage Checkpointing & Mid-Flow Resumption:** Persists complete inspectable raw artifacts and Active RCG snapshots at every boundary (`stage_01_m1`, `stage_02_m2`, `stage_03a_m3a_pass1`, `stage_03b_m3a_pass2`, `stage_04_wave_*`, `stage_05_m5`) alongside RCG 2 KV snapshots and `vault/gen_cache.json` so any run can be audited in high detail or resumed cleanly across Colab tunnel renewals.
4. **Mandatory Raw Intermediate RCG, Envelope-Transcript & Stage-Output Quality Audit Gates:** Never rely on pass/fail counters alone. At every stage boundary, verify `stage_messages.json` / `stage_messages_transcript.md` contains strictly `RCGReferenceEnvelope` packets passing `assert_reference_only_envelope` (zero raw side-channel payloads) and inspect both raw Active RCG state and raw stage artifacts:
   - `M1`: outer-door ingestion into extracted glossary terms (zero harness metadata, intact multi-line colon definitions), concepts, isolated data artifacts, live RCG 2 glossary handles written to the hub, and `RCGReferenceEnvelope` emission to `M2`.
   - `M2`: `@rcg/ops/*` state writes, active typed `RCGConnector` edges, certainty-weighted routing (`[0_5_6]`), propagated `circuit.received_context`, and strictly reference-only `RCGReferenceEnvelope` liaison dispatches.
   - `M3A`: verified `circuit.received_context` consumption alongside raw Pass-1 and Pass-2 YAML + settled plan (zero placeholder copies, zero duplicate or recursive `co-node` re-declarations, complete non-empty signatures, enforced Pass-2 merge pruning).
   - `M3B`: verified `circuit.received_context` consumption and raw saved code per wave (zero `_step_k`/`_cond_k` normalizer artifacts on Round 0, zero future imports, strict helper scoping).
   - `M3C`: verified `circuit.received_context` consumption, active `M3C` `ActiveRCGCircuit` queries, explicit `M3B`-vs-`M3C` conflict edges when specifications and code disagree, and raw authored `IO_CASES` checked directly for spec fidelity and helper coverage.
   - `M4`: raw diagnostic envelopes verifying `0` LLM calls, zero rubber-stamped behavioral helpers, and `M4` blame routing along typed `RCGConnector` edges.
   - `M5`: deterministic settled-RCG compilation, strict `0/0` PlanPlan RCG 1 archive emission, `@rcg/self/mind/*` `MindsEye` write-back, and honest post-hoc Cloud Tower held-out grading.
5. **Compute & Reporting Discipline:** Frozen `Qwen/Qwen2.5-Coder-14B-Instruct` runs exclusively on Colab GPU (explicitly reporting hardware and precision, e.g., `bfloat16` vs. `4bit-nf4-bfloat16`), deterministic test/grading suites run exclusively on Cloud Tower (`tower-submit`), and every benchmark reports the locked 6-column Markdown table (`Run | N | Pass % | Full | Part | Zero`).

## design

```yaml
inline:
  run_five_module_pipeline:
    description: run_five_module_pipeline (code (method)) defined inside five_module_pyramid_mind.
  checkpoint_and_resume_stage:
    description: checkpoint_and_resume_stage (code (method)) defined inside five_module_pyramid_mind.
  audit_stage_intermediate_artifacts:
    description: audit_stage_intermediate_artifacts (code (method)) defined inside five_module_pyramid_mind.
  grade_post_hoc_held_out:
    description: grade_post_hoc_held_out (code (function)) defined inside five_module_pyramid_mind.
```
