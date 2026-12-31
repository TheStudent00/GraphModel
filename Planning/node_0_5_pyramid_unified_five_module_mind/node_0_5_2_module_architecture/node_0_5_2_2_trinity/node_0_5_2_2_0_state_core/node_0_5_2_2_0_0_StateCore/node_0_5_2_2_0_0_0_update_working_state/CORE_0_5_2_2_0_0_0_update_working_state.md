---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core.StateCore.update_working_state
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: update_working_state
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_0_state_core/node_0_5_2_2_0_0_StateCore/node_0_5_2_2_0_0_0_update_working_state/CORE_0_5_2_2_0_0_0_update_working_state.md
super_node:
    name: StateCore
    path: ../CORE_0_5_2_2_0_0_StateCore.md
sub_nodes: []
---

# CORE 0_5_2_2_0_0_0 — update_working_state

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core.StateCore.update_working_state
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

Applies validated active-node, open-work, open-conflict, and budget deltas to `StateCore`, persists the snapshot into `@rcg/ops/<module_name>/state` via Write-Before-Send, and returns the updated `@rcg/ops/...` control URI.

## algorithm_and_behavior

1. **Validate Every Reference:** Assert that every string in `add_active_refs`, `close_work_refs`, `add_open_work_refs`, `add_conflict_refs`, and `resolve_conflict_refs` begins with `@rcg/`; raise `ValueError` on any violation before mutating state.
2. **Apply Deterministic Set/Order Deltas:**
   - Append new unique refs to `active_node_refs`, `open_work_refs`, and `open_conflict_refs` preserving insertion order.
   - Remove closed items from `open_work_refs` and resolved items from `open_conflict_refs`.
   - Apply numeric `budget_deltas` (`step_count`, `retry_count`, `gpu_calls_used`), rejecting negative decrements on monotonic counters.
3. **Write-Before-Send Commit:**
   - Serialize compact structured snapshot (`module_name`, `active_node_refs`, `open_work_refs`, `open_conflict_refs`, `budget_counters`, `status_note`) into `self.state_node_id` via `self.bridge` (when bound) and link active refs via typed `tracks_state` connectors in `self.circuit`.
4. **Return:** Return `self.state_node_id` so callers attach it as `RCGReferenceEnvelope.control_ref`.

## rcg_and_kv_invariants

- **Transactional Validation:** Either all refs validate and update atomically, or `ValueError` raises leaving prior `StateCore` lists untouched.
- **No Raw Prose Blobs:** `status_note` is capped to concise structured status tokens (`<= 240` chars) and validated for lexical purity.

## edge_cases_and_failure_modes

- **Duplicate Ref Addition:** Deduplicated idempotently without reordering existing refs.
- **Closing Non-Existent Work Ref:** Ignored safely (idempotent close) so retry replays never crash.

## design

```yaml
inputs:
- name: self
  type: StateCore
  description: Owning StateCore instance.
- name: add_active_refs
  type: Sequence[str]
  default: ()
  kw_only: true
  description: '@rcg/... node URIs entering active focus.'
- name: add_open_work_refs
  type: Sequence[str]
  default: ()
  kw_only: true
  description: '@rcg/... work items queued for completion.'
- name: close_work_refs
  type: Sequence[str]
  default: ()
  kw_only: true
  description: '@rcg/... work items marked completed.'
- name: add_conflict_refs
  type: Sequence[str]
  default: ()
  kw_only: true
  description: '@rcg/conflict/... refs opened during this step.'
- name: resolve_conflict_refs
  type: Sequence[str]
  default: ()
  kw_only: true
  description: '@rcg/conflict/... refs resolved.'
- name: budget_deltas
  type: Optional[Dict[str, int]]
  default: null
  kw_only: true
  description: Non-negative increments for budget counters.
- name: status_note
  type: str
  default: ''
  kw_only: true
  description: Optional short plain-English status line (<= 240 chars).
outputs:
  name: control_ref
  type: str
  description: Persisted @rcg/ops/<module_name>/state reference URI.
raises:
- type: ValueError
  description: Raised on any non-@rcg/ reference, negative monotonic budget delta, or banned lexical term.
```

Target: `Research/pyramid_graph_model/module_arch/trinity/state_core.py::StateCore.update_working_state`.
