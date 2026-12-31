---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core.StateCore.digest_state_handles
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: digest_state_handles
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_0_state_core/node_0_5_2_2_0_0_StateCore/node_0_5_2_2_0_0_1_digest_state_handles/CORE_0_5_2_2_0_0_1_digest_state_handles.md
super_node:
    name: StateCore
    path: ../CORE_0_5_2_2_0_0_StateCore.md
sub_nodes: []
---

# CORE 0_5_2_2_0_0_1 — digest_state_handles

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core.StateCore.digest_state_handles
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [StateCore](../CORE_0_5_2_2_0_0_StateCore.md)

## sub_nodes

*(none — leaf node)*

## definition

Renders a concise structured state brief (or caller-supplied `state_text`) and runs `StateCore`'s `local_depth=0` `2D` pyramid to produce 48-layer KV state handles for `ServiceCore` conditioning.

## algorithm_and_behavior

1. **Zero-LLM Short-Circuit:** If `not self.allow_llm` or `backend is None`, return `None` with `0` GPU calls.
2. **State Text Formatting:** Use explicit `state_text` when non-empty; otherwise deterministically format `active_node_refs`, `open_work_refs`, `open_conflict_refs`, and `budget_counters` into a compact plain-English state block (`State: ready.` fallback if all collections are empty).
3. **Pyramid Digestion (`local_depth=0`, `2d`):** Invoke `self.pyramid.forward(eff_text, backend, prior_rcg_summary=prior_rcg_summary, prior_latent_ids=prior_latent_ids)` (front-door already merged once by caller/core so `bridge=None` prevents duplicate scanning).
4. **Update Telemetry & Return:** Increment `self.budget_counters["gpu_calls_used"]` by total calls in `res.call_counts` and return `LosslessPyramidResult`.

## rcg_and_kv_invariants

- **Zero Local Depth Cost:** Guaranteed `res.local_depth_used == 0` so state digestion never consumes unnecessary `Local Up`/`Local Down` GPU cycles.
- **Zero-LLM Module Safety:** Modules with `allow_llm=False` never touch `backend`.

## edge_cases_and_failure_modes

- **Empty `StateCore` Collections:** Falls back cleanly to `"State: ready."` and yields a valid single-section `LosslessPyramidResult`.

## design

```yaml
inputs:
- name: self
  type: StateCore
  description: Owning StateCore instance.
- name: backend
  type: Any
  description: 48-layer KV backend (or None on zero-LLM modules).
- name: state_text
  type: str
  default: ''
  kw_only: true
  description: Optional explicit state text overriding auto-rendered structured state.
- name: prior_rcg_summary
  type: str
  default: ''
  kw_only: true
  description: Pre-merged canonical E4b prior notes.
- name: prior_latent_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Pre-merged live KV handle IDs.
outputs:
  name: state_result
  type: Optional[LosslessPyramidResult]
  description: 48-layer KV pyramid result for state handles, or None when allow_llm is False.
```

Target: `Research/pyramid_graph_model/module_arch/trinity/state_core.py::StateCore.digest_state_handles`.
