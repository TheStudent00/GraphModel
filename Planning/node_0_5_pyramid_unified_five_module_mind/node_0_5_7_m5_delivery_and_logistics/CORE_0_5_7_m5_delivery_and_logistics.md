---
id: graph_model.pyramid_unified_five_module_mind.m5_delivery_and_logistics
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: m5_delivery_and_logistics
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_7_m5_delivery_and_logistics/CORE_0_5_7_m5_delivery_and_logistics.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: assemble_delivery_report
      designation: code (function)
      in_file: true
    - name: route_logistics_envelope
      designation: code (method)
      in_file: true
    - name: compile_rcg1_planplan_tree
      designation: code (function)
      in_file: true
    - name: record_mindseye_telemetry
      designation: code (method)
      in_file: true
---

# CORE 0_5_7 — m5_delivery_and_logistics

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.m5_delivery_and_logistics
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- assemble_delivery_report — code (function) *(has_core: false)*
- route_logistics_envelope — code (method) *(has_core: false)*
- compile_rcg1_planplan_tree — code (function) *(has_core: false)*
- record_mindseye_telemetry — code (method) *(has_core: false)*

## definition

Strictly zero-LLM `M5` Final Delivery, Inter-Module Logistics Bus, PlanPlan RCG 1 Compiler, and Git-Backed `MindsEye` Meta-Telemetry (`Research/pyramid_graph_model/m5_delivery_report.py`, `mind_logistics.py`, `planplan_rcg1_compiler.py`, `rcg_git_mindseye_telemetry.py`). Reads the settled Active RCG with `0` LLM calls to compile the final assembled program and permanent strict `0/0` PlanPlan RCG 1 archive, transports RCG handles and typed envelopes cleanly without bypassing the RCG, audits raw intermediate RCG and module outputs at every stage, and writes `MindsEye` commit-timeline and ETA calibration telemetry back into the RCG self-model (`@rcg/self/mind/*`).

## contracts_and_invariants

1. **Active RCG Hub Read/Write Contract (`M5` Zero-LLM Compilation, `m5_llm_calls == 0`):** `M5` reads and compiles the settled Active RCG with strictly `0` LLM calls (`m5_llm_calls == 0`) via `m5_delivery_report.py` and `planplan_rcg1_compiler.py` into both the final assembled program and a permanent strict `0/0` PlanPlan `RCG 1` archive, surfacing verified outputs, any unresolved `CONFLICT_FLAGGED_M3B_VS_M3C` records, and any structural-only caveats honestly without glossing over failures.
2. **Typed RCG-Integrated Logistics Bus (`mind_logistics.py`):** Carries RCG handles and typed inter-module envelopes (`M1 -> M2`, `M2 -> M3A/M3B/M3C/M4/M5`, `M4 -> M3B` blame envelopes) cleanly without bypassing the Central Active RCG Hub, recording every handoff into an auditable stage transcript (`stage_messages.json` / `stage_messages_transcript.md`) with zero held-out grading leaks.
3. **Per-Stage Raw RCG & Module Artifact Audits:** Audits raw intermediate Active RCG state and raw module outputs at every stage boundary (`M1..M5`) prior to final compilation so stale handles, unpropagated context, or silent fallbacks are surfaced immediately.
4. **Strict `0/0` PlanPlan RCG 1 Compiler (`planplan_rcg1_compiler.py`):** Writes permanent, model-agnostic PlanPlan `CORE_*.md` and `CHECK_*.md` archives directly from the settled Active RCG, adhering strictly to `PROTOCOL.md §1` (real directories omit the `in_file` key entirely; `in_file: true` is used exclusively for small leaf `sub_node`s; strict lexical purity) so every live emitted RCG 1 tree passes `plan.sh check --strict` and `plan.sh hygiene --strict` with `0` errors and `0` warnings.
5. **RCG Self-Model Write-Back & `MindsEye` Telemetry (`rcg_git_mindseye_telemetry.py`):** Tracks per-stage git-timeline commits (`RCGGitTimeAxis`), SHA-256 module and clone identities, and deterministic `MindsEyeMetaLedger` attribution decomposing budget misses (`ETA_MISCALIBRATION` vs. `EXECUTION_INEFFICIENCY`) and structural upgrade deltas, writing `MindsEye` meta-telemetry back into the RCG self-model (`@rcg/self/mind/*`) so future runs learn from past calibration and execution deltas.

## design

```yaml
inline:
  assemble_delivery_report:
    description: assemble_delivery_report (code (function)) defined inside m5_delivery_and_logistics.
  route_logistics_envelope:
    description: route_logistics_envelope (code (method)) defined inside m5_delivery_and_logistics.
  compile_rcg1_planplan_tree:
    description: compile_rcg1_planplan_tree (code (function)) defined inside m5_delivery_and_logistics.
  record_mindseye_telemetry:
    description: record_mindseye_telemetry (code (method)) defined inside m5_delivery_and_logistics.
```
