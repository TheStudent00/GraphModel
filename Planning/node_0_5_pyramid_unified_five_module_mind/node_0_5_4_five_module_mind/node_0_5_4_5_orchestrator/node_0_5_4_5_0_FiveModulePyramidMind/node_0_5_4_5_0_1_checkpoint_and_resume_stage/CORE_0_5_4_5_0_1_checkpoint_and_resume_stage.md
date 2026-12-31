---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.checkpoint_and_resume_stage
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: checkpoint_and_resume_stage
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_5_orchestrator/node_0_5_4_5_0_FiveModulePyramidMind/node_0_5_4_5_0_1_checkpoint_and_resume_stage/CORE_0_5_4_5_0_1_checkpoint_and_resume_stage.md
super_node:
    name: FiveModulePyramidMind
    path: ../CORE_0_5_4_5_0_FiveModulePyramidMind.md
sub_nodes: []
---

# CORE 0_5_4_5_0_1 — checkpoint_and_resume_stage

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.checkpoint_and_resume_stage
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

Performs atomic stage checkpointing and mid-flow resumption across `stage_01_m1`, `stage_02_m2`, `stage_03a_m3a_pass1`, `stage_03b_m3a_pass2`, `stage_04_wave_*`, and `stage_05_m5`, persisting Active `RCG` snapshots, `vault/gen_cache.json`, and `RCG 2` KV manifests (`*_kv.json`) so long live GPU runs recover deterministically across Colab tunnel renewals without re-running completed stages.

## signature_and_data_shapes

```python
def checkpoint_and_resume_stage(
    self,
    *,
    stages_dir: Path,
    stage_name: str,
    spec_sha256: str,
    mode: str = "save",
    payload: Optional[Dict[str, Any]] = None,
    latent_ids: Sequence[str] = (),
) -> Optional[Dict[str, Any]]: ...
```

- **Stage Checkpoint Filenames:**
  - `stage_01_m1.json` + `stage_01_m1_kv.json` (contains `spec_sha256`, `apex_latent_id`, `leaf_latent_ids`, `section_latent_ids`, `global_up_latent_ids`, `global_down_latent_ids`, `handle_sigs`, `scan`, `overview`, `concept_nodes`, `worked_examples_by_symbol`, `data_artifacts`).
  - `stage_02_m2.json` (`work_orders`, `chronology_gate_g`, `@rcg/ops/*` refs).
  - `stage_03a_m3a_pass1.json` + `stage_03b_m3a_pass2.json` + `stage_03b_m3a_pass2_kv.json`.
  - `stage_04_wave_<w_idx>_<node_slug>.json` (verified isolated code, `passed`, `certainty_u`, `repair_rounds_used`, `conflict_reports`).
  - `stage_05_m5.json` + `vault/gen_cache.json` + `stage_messages.json`.

## rcg_reads_and_writes

- **Reads:** On `mode="resume"`, checks `spec_sha256` match against the current `task_spec`, verifies handle liveness via `backend.inspect` / `local_handles`, and falls back to `backend.import_handles_snapshot(*_kv.json)` or targeted `rehydrate` encoding (`m1.rehydrate.apex` / `m1.rehydrate.leaf_k`) when remote tunnel handles expired.
- **Writes:** On `mode="save"`, writes JSON checkpoints atomically via `_atomic_write_json` (`tempfile` + `os.replace`), exports `RCG 2` KV manifests via `backend.export_handles_snapshot(latent_ids)`, flushes `vault/gen_cache.json`, and registers stage stub handles (`_register_handle_stubs`) upon successful resume.

## algorithm_and_branching

1. Validate `stage_name` against allowed checkpoint prefixes and ensure `stages_dir` exists.
2. **Save Branch (`mode == "save"`):**
   - Attach `spec_sha256` and `handle_sigs` (`sig64` vectors) to `payload`, write `<stage_name>.json` atomically via `_atomic_write_json`, and if `latent_ids` is non-empty and `backend.export_handles_snapshot` is callable, export `<stage_name>_kv.json` atomically.
3. **Resume Branch (`mode == "resume"`):**
   - Load `<stage_name>.json` if present; abort resume (returning `None`) if `saved["spec_sha256"] != spec_sha256` so stale caches from different tasks never contaminate a run.
   - Probe primary handle liveness (`_is_handle_live_on_backend`): if non-live on a remote/fresh server, call `backend.import_handles_snapshot(<stage_name>_kv.json)` and re-probe up to 3 section handles.
   - If `import_handles_snapshot` is unavailable or fails while `stage_03b_m3a_pass2.json` exists, re-encode `task_spec` + saved sections via `backend.encode_batch` (`rehydrated_grounding_only=True`) and refresh `*_kv.json`.
   - Populate `backend.local_handles` stubs (`_register_handle_stubs`) with preserved `sig64` vectors and reconstruct `LosslessPyramidResult` / `TwoPassOntologyResult` / wave `NodeVerificationOutcome` objects.

## edge_cases_and_invariants

- **Spec-Digest Isolation:** Any mismatch between `saved["spec_sha256"]` and current `task_spec` SHA-256 invalidates checkpoint reuse immediately, preventing cross-task state leakage.
- **Wave Recheck Safety:** Resumed passing wave outcomes are re-evaluated against live check functions (`_invoke_node_checks`) unless `reuse_saved_failed_waves=True`; failing rechecks unlink the stale wave JSON and re-synthesize cleanly.
- **Atomic File Writes:** All JSON and KV manifest writes use temp-file + `os.replace` so interrupted Colab sessions never leave truncated JSON checkpoints.

## design

```yaml
inputs:
  - name: self
    type: FiveModulePyramidMind
    description: "Orchestrator instance."
  - name: stages_dir
    type: Path
    kw_only: true
    description: "Run stages directory holding stage_01..stage_05 JSON and KV files."
  - name: stage_name
    type: str
    kw_only: true
    description: "Checkpoint identifier (stage_01_m1, stage_02_m2, stage_03a_m3a_pass1, stage_03b_m3a_pass2, stage_04_wave_*, stage_05_m5)."
  - name: spec_sha256
    type: str
    kw_only: true
    description: "SHA-256 digest of task_spec preventing stale cross-task cache hits."
  - name: mode
    type: str
    default: '"save"'
    kw_only: true
    description: "Operation mode ('save' or 'resume')."
  - name: payload
    type: Optional[Dict[str, Any]]
    default: "None"
    kw_only: true
    description: "Serializable stage state dictionary required when mode='save'."
  - name: latent_ids
    type: Sequence[str]
    default: "()"
    kw_only: true
    description: "Live 48-layer RCG 2 handle IDs exported to *_kv.json when mode='save'."
outputs:
  name: stage_state
  type: Optional[Dict[str, Any]]
  description: "Persisted or rehydrated stage dictionary (None if no valid checkpoint matches spec_sha256)."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: "TwoTierLatentVault / TwoRCGBridge"
    description: "Coordinates vault/gen_cache.json and RCG 2 KV snapshot export/import."
```

Phase B target: `Research/pyramid_graph_model/mind/orchestrator.py` (`FiveModulePyramidMind.checkpoint_and_resume_stage`).
