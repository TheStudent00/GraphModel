---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.run_five_module_pipeline
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: run_five_module_pipeline
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_5_orchestrator/node_0_5_4_5_0_FiveModulePyramidMind/node_0_5_4_5_0_0_run_five_module_pipeline/CORE_0_5_4_5_0_0_run_five_module_pipeline.md
super_node:
    name: FiveModulePyramidMind
    path: ../CORE_0_5_4_5_0_FiveModulePyramidMind.md
sub_nodes: []
---

# CORE 0_5_4_5_0_0 — run_five_module_pipeline

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.run_five_module_pipeline
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [FiveModulePyramidMind](../CORE_0_5_4_5_0_FiveModulePyramidMind.md)

## sub_nodes

*(none yet)*

## definition

Executes the star/hub `M1 -> M2 -> M3A -> bottom-up waves (M3B/M3C/M4) -> M5` cognitive pipeline centered on `[0_5_0]` under strict `RCGReferenceEnvelope` handoffs, enforcing `assert_zero_task_leaks()`, `node_checks_map={}`, and `root_checks_fn=None` for honest zero-leak runs with surgical `sub_node` repair and `M3A` sub-pyramid resplitting.

## signature_and_data_shapes

```python
def run_five_module_pipeline(
    self,
    task_spec: str,
    *,
    root_name: str,
    required_symbols: Sequence[str],
    node_checks_map: Optional[Dict[str, Callable[..., Any]]] = None,
    root_checks_fn: Optional[Callable[..., Any]] = None,
    worked_examples_by_symbol: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
    planplan_out_dir: Optional[str | Path] = None,
    progress_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    allow_partial_delivery: bool = False,
    stage_checkpoint_dir: Optional[str | Path] = None,
    resume_from_stage: Optional[str] = None,
    reuse_saved_failed_waves: bool = False,
    leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
    stop_after: str = "full",
    run_dir: Optional[str | Path] = None,
) -> FiveModuleMindResult: ...
```

- **Honest Zero-Leak Defaults:** Production and benchmark invocations pass `node_checks_map={}` and `root_checks_fn=None`, forcing `M3C` (`[0_5_4_2_2]`) and `M1` `@rcg/input_analysis/data/*` to supply all behavioral checks.
- **Return `FiveModuleMindResult`:** Bundles `m1_result`, `m2_dispatch`, `ontology_result`, `node_outcomes`, `assembled_code`, `root_verified`, `monolithic_debug_calls == 0`, `m5_package`, `m2_output_dispatch`, `mindseye_telemetry`, `logistics_bus`, `m5_delivered`, `delivery_mode`, `m5_delivery_status`, `m5_report_json_path`, `m5_report_md_path`, `m5_boundary_audit`, `general_lab_summary` (compat report dict), and `conflict_reports`.

## rcg_reads_and_writes

- **Reads:** Dereferences `@rcg/...` references at every stage boundary (`M1` overview/data, `M2` `@rcg/ops/*` wave orders, `M3A` ontology + ratified `@rcg/plan/<nid>` interfaces + `co-node` contracts + `received_context`, `M3B` `@rcg/code/node/<slug>`, `M3C` `IO_CASES`, `M4` `Rung 0` / blame / conflict refs) via `[0_5_0_0]`.
- **Writes:** Registers `@rcg/self/mind/*` at startup, routes every inter-module hop through `MindLogisticsBus` under `assert_reference_only_envelope` (`[0_5_1_1_0]`), updates `@rcg/plan/<nid>` in place via `M3A` ratification during Stage-4 waves, applies `MindsEye` `ProposeGlobalUpdate` mutations onto `M3A` / `[0_5_0]`, persists stage checkpoints via `checkpoint_and_resume_stage` (`[0_5_4_5_0_1]`), and triggers `M5` delivery + `MindsEye` run telemetry.

## algorithm_and_branching

1. Execute `assert_zero_task_leaks()`, register `@rcg/self/mind/*`, validate `resume_from_stage` (`{None, "m1_input", "m2_coord", "m3a_pass1", "m3a_pass2", "waves"}`) and `stop_after` (`{"m1_input", "m2_coord", "m3a", "full"}`).
2. **Stage 1 (`M1`):** Run `m1.analyze` (or restore via `checkpoint_and_resume_stage`), emit `RCGReferenceEnvelope` to `M2`, checkpoint `stage_01_m1`, and exit early if `stop_after == "m1_input"`.
3. **Stage 2 (`M2`):** Run `m2.plan_and_dispatch(["implementation_liaison", "laboratory_liaison"])` with `ChronologyInertGate` (`g=0.0`) ETA stripping, checkpoint `stage_02_m2`, and exit early if `stop_after == "m2_coord"`.
4. **Stage 3 (`M3A`):** Run Pass 1 (`stage_03a_m3a_pass1`) + Pass 2 (`stage_03b_m3a_pass2`) ontology expansion and `co-node` contract lock, propagate `ActiveRCGCircuit`, checkpoint, and exit early if `stop_after == "m3a"`.
5. **Stage 4 (Bottom-Up Ratification Waves `M3B -> M3A -> M3C -> M4`):** Place atomic exception nodes in wave `0` and schedule any class `__init__` node ahead of instance methods on the same `oop_owner_class`. For each node in wave order: assemble verified dependencies via OOP-aware `_assemble_bottom_up_code(..., nodes_by_id=live_nodes)` consuming ratified lower-wave interfaces (folding `oop_role == "method"` nodes into their `oop_owner_class` `ClassDef` with `self` preservation, hoisting unique imports/`__future__`, and AST-deduplicating top-level definitions); synthesize via `M3B` and register candidate code at `@rcg/code/node/<slug>` and dependency code **strictly once** at `@rcg/code/deps/<slug>` (zero duplicated `assembled_deps_code` inside the candidate record); send a strict `RCGReferenceEnvelope` (`@rcg/code/node/<slug>` + `@rcg/plan/<nid>`) to `M3A` so `ratify_plan_node_from_code_ref` updates `@rcg/plan/<nid>` in place in the RCG (preserving any `prompt_locked_signature`); dispatch a strict `RCGReferenceEnvelope` carrying updated `@rcg/plan/<nid>` to `M3C` (without feeding `M3B`'s raw logic body into test generation) to author behavioral `IO_CASES`; verify via `M4` using explicit ratified `oop_owner_class` / `oop_method_name` (`0` LLM calls inside `M4`), propagating ratified interfaces to subsequent waves; run `_attempt_surgical_subnode_repairs` on blamed `sub_node`s, trigger `m3a.expand_node_subpyramid_in_place` on oversized leaves (`resplit_requested`), checkpoint each `stage_04_wave_*`, and incrementally flush `stage_messages.json` + `stage_messages_transcript.md` after every completed wave node.
6. **Stage 5 (Assembled Check & `M5` Exit Door):** Assemble the final module via OOP-aware `_assemble_bottom_up_code(ordered_ids, verified_code_by_id, nodes_by_id=ont_res.nodes)`, run `verifier.verify_assembled_module`, localize remaining failures via `select_repair_target_respecting_shield`, enforce `required_symbols` and `not all_conflicts`, invoke `M2` `delivery_liaison` + `M5` `assemble_delivery_report` + `record_mindseye_telemetry` + `compile_rcg1_planplan_tree`, run `audit_stage_intermediate_artifacts`, and return `FiveModuleMindResult`.

## edge_cases_and_invariants

- **Stage-4 Per-Node Ratification (`M3B -> M3A -> M3C -> M4`):** Every node's realized calling form is ratified onto `@rcg/plan/<nid>` in place by `M3A` before `M3C` test authoring, `M4` verification (`oop_owner_class` / `oop_method_name`), and higher-wave consumption, without feeding `M3B`'s raw logic body into `M3C`.
- **Single-Source Dependency Reference & OOP Component Folding:** Dependency source is registered strictly once under `@rcg/code/deps/<slug>` (never duplicated inside `@rcg/code/node/<slug>`), and `_assemble_bottom_up_code(..., nodes_by_id=...)` folds `oop_role == "method"` nodes into their declared `oop_owner_class` `ClassDef` so Wave 2+ callers and final `M5` assembly invoke component methods cleanly without stray top-level `self` definitions or `AttributeError`.
- **Incremental Envelope Transcript Persistence:** `stage_messages.json` and `stage_messages_transcript.md` are flushed after every completed wave node so halted or resumed runs retain the full live reference-only envelope audit trail.
- **Conflict Non-Bypass:** Any non-empty `all_conflicts` list (`CONFLICT_FLAGGED_M3B_VS_M3C`) forces `root_verified = False` and routes `M5` into `ESCALATED_SOLVED_VS_OPEN`, never `VERIFIED_DELIVERED`.
- **Exception-First Wave Ordering:** Atomic exception classes are always hoisted into wave `0` before any callable function or method so downstream imports/definitions never hit unbound exception names.
- **Zero Side-Channel Leakage:** Every `M2 -> M3` dispatch strips all ETA/budget keys and prose via `strip_eta_from_payload` / `strip_eta_from_text` and passes `assert_reference_only_envelope`.

## design

```yaml
inputs:
  - name: self
    type: FiveModulePyramidMind
    description: "Orchestrator instance."
  - name: task_spec
    type: str
    description: "External task specification string entering solely via M1 outer door."
  - name: root_name
    type: str
    kw_only: true
    description: "Primary module/entrypoint root identifier."
  - name: required_symbols
    type: Sequence[str]
    kw_only: true
    description: "Mandatory top-level symbol names verified in final assembled code."
  - name: node_checks_map
    type: Optional[Dict[str, Callable[..., Any]]]
    default: "None"
    kw_only: true
    description: "Must remain empty {} on honest zero-leak runs."
  - name: root_checks_fn
    type: Optional[Callable[..., Any]]
    default: "None"
    kw_only: true
    description: "Must remain None on honest zero-leak runs (grading is post-hoc)."
  - name: worked_examples_by_symbol
    type: Optional[Dict[str, Sequence[Dict[str, Any]]]]
    default: "None"
    kw_only: true
    description: "Optional specification examples ingested via M1 data nodes."
  - name: planplan_out_dir
    type: Optional[Path]
    default: "None"
    kw_only: true
    description: "Optional target directory for RCG 1 archive emission."
  - name: progress_callback
    type: Optional[Callable[[str, Dict[str, Any]], None]]
    default: "None"
    kw_only: true
    description: "Optional telemetry hook invoked at each milestone."
  - name: allow_partial_delivery
    type: bool
    default: "False"
    kw_only: true
    description: "Permits M5 Solved-vs-Open escalation report when full pass is not achieved."
  - name: stage_checkpoint_dir
    type: Optional[Path]
    default: "None"
    kw_only: true
    description: "Directory for stage_01..stage_05 atomic JSON checkpoints."
  - name: resume_from_stage
    type: Optional[str]
    default: "None"
    kw_only: true
    description: "Optional resume anchor (m1_input, m2_coord, m3a_pass1, m3a_pass2, waves)."
  - name: reuse_saved_failed_waves
    type: bool
    default: "False"
    kw_only: true
    description: "When True, reuses saved failed wave outcomes during forensic replay."
  - name: leaf_probe_runner
    type: Optional[Callable[[str, str], Tuple[int, str, str]]]
    default: "None"
    kw_only: true
    description: "Optional isolated subprocess/Cloud Tower probe runner."
  - name: stop_after
    type: str
    default: '"full"'
    kw_only: true
    description: "Early-stop boundary (m1_input, m2_coord, m3a, or full)."
  - name: run_dir
    type: Optional[Path]
    default: "None"
    kw_only: true
    description: "Optional run output directory for transcripts, stage JSONs, and M5 reports."
outputs:
  name: pipeline_result
  type: FiveModuleMindResult
  description: "Complete end-to-end execution result, boundary audit, telemetry, and delivery package."
raises:
  - type: ValueError
    description: "Raised on unsupported resume_from_stage or stop_after values."
  - type: ReferenceOnlyViolationError
    description: "Raised if any internal hop breaches strict RCGReferenceEnvelope invariants."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.checkpoint_and_resume_stage
    name: checkpoint_and_resume_stage
    contract: "Persists and restores stage_01..stage_05 artifacts and KV snapshots."
    description: "Called at every major stage boundary."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.audit_stage_intermediate_artifacts
    name: audit_stage_intermediate_artifacts
    contract: "Verifies raw stage artifacts and stage_messages.json conformance."
    description: "Guards every stage transition against silent fallbacks or leaks."
```

Phase B target: `Research/pyramid_graph_model/mind/orchestrator.py` (`FiveModulePyramidMind.run_five_module_pipeline`; compat `FiveModulePyramidMind.run`).
