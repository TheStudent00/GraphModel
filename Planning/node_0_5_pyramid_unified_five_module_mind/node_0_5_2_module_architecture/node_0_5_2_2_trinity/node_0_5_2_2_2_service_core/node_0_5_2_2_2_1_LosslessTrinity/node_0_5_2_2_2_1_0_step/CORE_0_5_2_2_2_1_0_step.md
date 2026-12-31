---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.LosslessTrinity.step
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: step
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_2_service_core/node_0_5_2_2_2_1_LosslessTrinity/node_0_5_2_2_2_1_0_step/CORE_0_5_2_2_2_1_0_step.md
super_node:
    name: LosslessTrinity
    path: ../CORE_0_5_2_2_2_1_LosslessTrinity.md
sub_nodes: []
---

# CORE 0_5_2_2_2_1_0 — step

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.LosslessTrinity.step
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [LosslessTrinity](../CORE_0_5_2_2_2_1_LosslessTrinity.md)

## sub_nodes

*(none — leaf node)*

## definition

Orchestrates one complete 3-Core `Trinity` cycle: validates incoming `RCGReferenceEnvelope`, executes `<1 ms` front-door scanning, digests `StateCore`, gates `ContextCore` on-demand, runs `ServiceCore`, and returns handles plus telemetry.

## algorithm_and_behavior

1. **Optional Envelope Validation:** When `envelope` is provided, validate via `assert_reference_only_envelope(envelope)` (`[0_5_1_1]`) and extract `target_ref = envelope.target_ref` and `context_refs = envelope.ref_ids`.
2. **Per-Core Front-Door Scanning (`<1 ms`):**
   - If `eff_bridge = bridge or self.service.bridge` exposes `attach_core_front_door_context`, derive `eff_scope` (default `"@rcg/global"`) and `eff_source` (explicit `source_node_id` or `f"@rcg/{self.module_name}"`).
   - Scan active core texts (`state`, `context` when waking, and `service`), store hits in `front_door_scans[core_name]`, and merge idempotently via `_merge_front_door_prior` into `eff_summaries` and `eff_latents`.
3. **Execute `StateCore`:** Call `st_res = self.state.digest_state_handles(backend, state_text=state_text, prior_rcg_summary=eff_summaries["state"], prior_latent_ids=eff_latents["state"])`.
4. **Conditionally Activate `ContextCore`:** Call `ctx_out = self.context.activate_rcg_context(backend, target_ref=target_ref, context_text=context_text, envelope=envelope, prior_rcg_summary=eff_summaries["context"], prior_latent_ids=eff_latents["context"], context_refs=context_refs, scope_node_id=eff_scope, force_activate=force_context_activate)`. When dormant, `ctx_res = None` and `0` GPU calls occur for `ContextCore`.
5. **Execute `ServiceCore`:** Collect conditioning `state_latent_ids` (from `st_res.apex_handle.latent_id` if present) and `context_latent_ids` (from `ctx_out["latent_ids"]` plus `ctx_res.apex_handle.latent_id` if awake), then run `svc_res = self.service.execute_service_step(service_text, backend, prior_rcg_summary=eff_summaries["service"], prior_latent_ids=eff_latents["service"], context_latent_ids=ctx_lids, state_latent_ids=st_lids, evidence_sections=evidence_sections, commit_node_id=commit_node_id)`.
6. **Return Structured Output Dict:** Return `{"module_name": self.module_name, "apex_handle": svc_res.apex_handle, "leaf_handles": svc_res.leaf_handles, "core_results": {"state": st_res, "context": ctx_res, "service": svc_res}, "front_door_scans": front_door_scans, "context_dormant": bool(ctx_out["dormant"]), "attention_gains": dict(ctx_out.get("attention_gains") or {})}`.

## rcg_and_kv_invariants

- **No Double Front-Door Scanning:** `StateCore` and `ServiceCore` receive pre-merged `eff_summaries` and `eff_latents` with `bridge=None` inside their inner `pyramid.forward` calls.
- **On-Demand Context Efficiency:** Keeps `ContextCore` dormant (`context_dormant=True`, `0` GPU calls) on pure-local steps while waking automatically whenever prior notes, `received_context`, or incident RCG edges exist.

## edge_cases_and_failure_modes

- **Legacy Callers Passing Only `(service_text, backend)`:** All new envelope/dormancy parameters default safely so existing call sites (`step(service_text, backend, state_text=..., context_text=..., bridge=...)`) remain 100% compatible.
- **Invalid Envelope Leak:** Raises `ValueError` at step 1 before any GPU calls.

## design

```yaml
inputs:
- name: self
  type: LosslessTrinity
  description: Owning Trinity instance.
- name: service_text
  type: str
  description: Primary service text to digest.
- name: backend
  type: Any
  description: 48-layer lossless KV backend.
- name: state_text
  type: str
  default: 'State: ready.'
  kw_only: true
  description: StateCore text brief.
- name: context_text
  type: str
  default: 'Context: active.'
  kw_only: true
  description: ContextCore text brief (default sentinel stays dormant unless RCG signals exist).
- name: prior_rcg_summary
  type: str
  default: ''
  kw_only: true
  description: Caller-supplied canonical E4b prior notes.
- name: prior_latent_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Caller-supplied live KV handle IDs.
- name: evidence_sections
  type: Optional[Sequence[str]]
  default: null
  kw_only: true
  description: Optional external evidence texts for 3D bases.
- name: bridge
  type: Any
  default: null
  kw_only: true
  description: Optional TwoRCGBridge override.
- name: exclude_node_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Node IDs excluded from front-door prior matching.
- name: scope_node_id
  type: str
  default: '@rcg/global'
  kw_only: true
  description: G3 glossary scope URI.
- name: source_node_id
  type: str
  default: ''
  kw_only: true
  description: Provenance URI for auto-ingested glossary definitions.
- name: envelope
  type: Optional[Any]
  default: null
  kw_only: true
  description: Optional incoming RCGReferenceEnvelope validated at entry.
- name: commit_node_id
  type: str
  default: ''
  kw_only: true
  description: Optional @rcg/... URI to persist ServiceCore handles.
- name: force_context_activate
  type: bool
  default: false
  kw_only: true
  description: Force ContextCore execution even when dormant gate would skip.
outputs:
  name: trinity_output
  type: Dict[str, Any]
  description: Dict with module_name, apex_handle, leaf_handles, core_results, front_door_scans, context_dormant,
    and attention_gains.
raises:
- type: ValueError
  description: Raised if envelope violates strict reference-only rules.
- type: RuntimeError
  description: Raised if invoked on a zero-LLM Trinity (allow_llm=False).
```

Target: `Research/pyramid_graph_model/module_arch/trinity/service_core.py::LosslessTrinity.step`.
