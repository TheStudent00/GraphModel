---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.ServiceCore.execute_service_step
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: execute_service_step
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_2_service_core/node_0_5_2_2_2_0_ServiceCore/node_0_5_2_2_2_0_0_execute_service_step/CORE_0_5_2_2_2_0_0_execute_service_step.md
super_node:
    name: ServiceCore
    path: ../CORE_0_5_2_2_2_0_ServiceCore.md
sub_nodes: []
---

# CORE 0_5_2_2_2_0_0 — execute_service_step

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.ServiceCore.execute_service_step
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ServiceCore](../CORE_0_5_2_2_2_0_ServiceCore.md)

## sub_nodes

*(none — leaf node)*

## definition

Executes one multi-basis 48-layer KV Pyramid service pass conditioned on `StateCore` and activated `ContextCore` KV handles under canonical `V6`/`B3`/`E4b` templates, optionally committing outputs into `[0_5_0]` via Write-Before-Send.

## algorithm_and_behavior

1. **Zero-LLM Guard:** If `not self.allow_llm`, immediately raise `RuntimeError`.
2. **Merge Conditioning KV Handle IDs:** Combine deduplicated live KV handle IDs in strict priority order: `(*prior_latent_ids, *context_latent_ids, *state_latent_ids)` so high-certainty `ContextCore` handles and focal priors lead when `forward` attaches prior KV handles at `L0`.
3. **Run Multi-Basis Pyramid:** Call `self.pyramid.forward(service_text, backend, prior_rcg_summary=prior_rcg_summary, prior_latent_ids=merged_lids, evidence_sections=evidence_sections, relevance_scorer=relevance_scorer)` (`bridge=None` when front-door was already merged by `LosslessTrinity.step`).
4. **Optional Write-Before-Send Artifact Commit:** When `commit_node_id` is provided and `self.bridge is not None`, register the resulting `apex_handle` and `leaf_handles` under `commit_node_id` in `TwoRCGBridge` (`RCG 2`) so downstream modules dereference the new handles strictly by `@rcg/...` reference.
5. **Return:** Return `LosslessPyramidResult`.

## rcg_and_kv_invariants

- **Canonical Prompt Guarantee:** All `mix_batch` ops inside `self.pyramid.forward` use `unified_up_instruction` (`V6`) and `unified_down_instruction` (`B3`) with zero ad-hoc prompt overrides.
- **Deterministic Handle Priority:** Deduplicates conditioning handle IDs without losing `Rung 0` context priority.

## edge_cases_and_failure_modes

- **`allow_llm=False`:** Raises `RuntimeError` with zero GPU calls.
- **`evidence_sections` Passed on `2d` Basis:** Ignored harmlessly by `2d` branch while preserved for `3d` bases.

## design

```yaml
inputs:
- name: self
  type: ServiceCore
  description: Owning ServiceCore instance.
- name: service_text
  type: str
  description: Focal task/section text to digest through the service pyramid.
- name: backend
  type: Any
  description: 48-layer lossless KV backend.
- name: prior_rcg_summary
  type: str
  default: ''
  kw_only: true
  description: Canonical deduplicated E4b prior notes.
- name: prior_latent_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Primary prior KV handle IDs.
- name: context_latent_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Activated ContextCore KV handle IDs.
- name: state_latent_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Digested StateCore KV handle IDs.
- name: evidence_sections
  type: Optional[Sequence[str]]
  default: null
  kw_only: true
  description: Optional external evidence texts for 3D pairwise bases.
- name: relevance_scorer
  type: Optional[Callable[[str, str, Any, Any], float]]
  default: null
  kw_only: true
  description: Optional custom 3D pair relevance scorer.
- name: commit_node_id
  type: str
  default: ''
  kw_only: true
  description: Optional @rcg/... URI under which to persist resulting apex/leaf KV handles.
outputs:
  name: service_result
  type: LosslessPyramidResult
  description: Completed multi-basis 48-layer KV pyramid result with apex and anchored leaf handles.
raises:
- type: RuntimeError
  description: Raised immediately when self.allow_llm is False.
```

Target: `Research/pyramid_graph_model/module_arch/trinity/service_core.py::ServiceCore.execute_service_step`.
