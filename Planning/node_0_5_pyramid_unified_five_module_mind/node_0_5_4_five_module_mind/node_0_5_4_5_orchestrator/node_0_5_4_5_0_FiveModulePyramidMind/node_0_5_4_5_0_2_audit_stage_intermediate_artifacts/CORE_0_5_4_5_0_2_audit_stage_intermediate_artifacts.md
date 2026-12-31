---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.audit_stage_intermediate_artifacts
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: audit_stage_intermediate_artifacts
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_5_orchestrator/node_0_5_4_5_0_FiveModulePyramidMind/node_0_5_4_5_0_2_audit_stage_intermediate_artifacts/CORE_0_5_4_5_0_2_audit_stage_intermediate_artifacts.md
super_node:
    name: FiveModulePyramidMind
    path: ../CORE_0_5_4_5_0_FiveModulePyramidMind.md
sub_nodes: []
---

# CORE 0_5_4_5_0_2 — audit_stage_intermediate_artifacts

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.audit_stage_intermediate_artifacts
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [FiveModulePyramidMind](../CORE_0_5_4_5_0_FiveModulePyramidMind.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministic raw-artifact and envelope-transcript auditor verifying every stage boundary (`M1` glossary/data purity, `M2` `@rcg/ops/*` + reference-only dispatches, `M3A` `received_context` + zero duplicate `co-node`s + merge pruning, `M3B` clean Round-0 code + zero `_step_k`/future imports, `M3C` direct `ActiveRCGCircuit` queries + conflict edges, `M4` `0` LLM calls + `structural-only` `<0.70`, `M5` `0` LLM calls + `0/0` `RCG 1` archive) alongside `assert_reference_only_envelope` across `stage_messages.json`.

## signature_and_data_shapes

```python
def audit_stage_intermediate_artifacts(
    self,
    run_dir: Path | str,
    *,
    bridge: Optional[TwoRCGBridge] = None,
    stage: str = "all",
) -> Dict[str, Any]: ...
```

- **Inspected Run Artifacts:** `stage_messages.json`, `stage_messages_transcript.md`, `stage_01_m1_overview.json`, `stage_02_m2.json`, `stage_03_m3a_plan.json`, `stage_04_wave_*.json`, `stage_05_m5_report.json`, and emitted `RCG 1` `Planning/` archives.
- **Return Dict Schema:** `{"passed": bool, "stage": str, "envelope_audit": Dict[str, Any], "per_stage_checks": Dict[str, Dict[str, Any]], "violations": List[str]}`.

## rcg_reads_and_writes

- **Reads:** Loads raw saved JSON/Markdown files from `run_dir` and `stages_dir` directly from disk (never relying on synthetic boolean counters alone), queries `bridge.circuit` (`ActiveRCGCircuit`, `[0_5_0_2]`) to verify non-empty `received_context`, `@rcg/ops/*` nodes, and typed `RCGConnector` edges (`m3b_vs_m3c_conflict`, `blames_sub_node`).
- **Writes:** Pure read-only forensic auditor with zero mutations to `[0_5_0]` or stage artifacts; optionally writes `stage_audit_report.json` when requested by caller outside `[0_5_0]`.

## algorithm_and_branching

1. **Envelope & Transcript Gate:** Scan `stage_messages.json` and `stage_messages_transcript.md` via `audit_envelope_transcript` / `assert_reference_only_envelope` (`[0_5_1_1]`), verifying `0` raw payload keys and `0` `ETA` leaks to `M3`.
2. **`M1` Raw Check:** Inspect `stage_01_m1_overview.json` for clean glossary terms (zero harness metadata, intact multi-line colon definitions), isolated `@rcg/input_analysis/data/*` artifacts, and live `RCG 2` handles.
3. **`M2` Raw Check:** Inspect `stage_02_m2.json` and `[0_5_0]` `@rcg/ops/*` nodes, typed `RCGConnector` edges, certainty-weighted routing (`[0_5_0_3]`), and propagated `received_context`.
4. **`M3A` Raw Check:** Inspect `stage_03_m3a_plan.json` for `received_context` consumption, complete non-empty signatures (`non_blank_contracts_count`), zero placeholder stubs, zero duplicate/recursive `co-node`s, and Pass-2 merge pruning.
5. **`M3B` Raw Check:** Inspect raw saved code in `stage_04_wave_*.json` for `received_context` consumption, `0` `_step_k`/`_cond_k` artifacts on Round `0`, `0` future imports, and strict helper scoping.
6. **`M3C` Raw Check:** Inspect authored `IO_CASES` for `received_context` consumption, direct `ActiveRCGCircuit` queries, spec token fidelity, and explicit `CONFLICT_FLAGGED_M3B_VS_M3C` / `m3b_vs_m3c_conflict` edges.
7. **`M4` & `M5` Raw Check:** Verify `m4_llm_calls == 0`, zero rubber-stamped behavioral helpers (`structural-only` `<0.70`), `blames_sub_node` routing, `m5_llm_calls == 0`, `0/0` `RCG 1` archive status, and `@rcg/self/mind/*` telemetry write-back.

## edge_cases_and_invariants

- **Zero Counter-Only Acceptance:** A run claiming `passed=True` with blank `stage_03_m3a_plan.json` contracts, placeholder Round-0 `_step_k` code, rubber-stamped `structural-only` helpers at `>=0.85`, or raw-payload transcript leaks MUST fail `audit_stage_intermediate_artifacts`.
- **Stage-Selective Invocation:** Passing `stage="m3a"` or `stage="m4"` audits only that stage plus the envelope transcript so incremental debugging runs fast (`< 50 ms`).

## design

```yaml
inputs:
  - name: self
    type: FiveModulePyramidMind
    description: "Orchestrator instance."
  - name: run_dir
    type: Path
    description: "Run directory containing stage transcripts, stage JSONs, and wave artifacts."
  - name: bridge
    type: Optional[TwoRCGBridge]
    default: "None"
    kw_only: true
    description: "Optional live TwoRCGBridge for checking ActiveRCGCircuit received_context and connectors."
  - name: stage
    type: str
    default: '"all"'
    kw_only: true
    description: "Stage filter ('all', 'm1', 'm2', 'm3a', 'm3b', 'm3c', 'm4', 'm5')."
outputs:
  name: audit_report
  type: Dict[str, Any]
  description: "Structured pass/fail gate, per-stage diagnostic checks, and violation list."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.audit_envelope_transcript
    name: audit_envelope_transcript
    contract: "Verifies 100% RCGReferenceEnvelope conformance across stage_messages.json."
    description: "Provides envelope_audit sub-report."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m5_final_delivery.audit_delivery_boundaries
    name: audit_delivery_boundaries
    contract: "Checks zero M3 ETA leaks and zero M4/M5 LLM calls."
    description: "Shared boundary audit logic."
```

Phase B target: `Research/pyramid_graph_model/mind/orchestrator.py` (`FiveModulePyramidMind.audit_stage_intermediate_artifacts`).
