---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core.StateCore
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: StateCore
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_0_state_core/node_0_5_2_2_0_0_StateCore/CORE_0_5_2_2_0_0_StateCore.md
super_node:
    name: state_core
    path: ../CORE_0_5_2_2_0_state_core.md
sub_nodes:
    - name: update_working_state
      path: node_0_5_2_2_0_0_0_update_working_state/CORE_0_5_2_2_0_0_0_update_working_state.md
    - name: digest_state_handles
      path: node_0_5_2_2_0_0_1_digest_state_handles/CORE_0_5_2_2_0_0_1_digest_state_handles.md
---

# CORE 0_5_2_2_0_0 — StateCore

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core.StateCore
- **level:** 5
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [state_core](../CORE_0_5_2_2_0_state_core.md)

## sub_nodes

- [update_working_state](node_0_5_2_2_0_0_0_update_working_state/CORE_0_5_2_2_0_0_0_update_working_state.md) — Applies validated active-node, open-work, open-conflict, and budget deltas to `StateCore`, persists the snapshot into `@rcg/ops/<module_name>/state` via Write-Before-Send, and returns the updated `@rcg/ops/...` control URI.
- [digest_state_handles](node_0_5_2_2_0_0_1_digest_state_handles/CORE_0_5_2_2_0_0_1_digest_state_handles.md) — Renders a concise structured state brief (or caller-supplied `state_text`) and runs `StateCore`'s `local_depth=0` `2D` pyramid to produce 48-layer KV state handles for `ServiceCore` conditioning.

## definition

Mutable working-state subclass of `LosslessCore` (`local_depth=0`, `pyramid_basis='2d'`) maintaining structured active `@rcg/...` node IDs, open items, conflict refs, and budget counters backed by `@rcg/ops/<module_name>/state`.

## algorithm_and_behavior

- **Constructor (`__init__`):** Calls `super().__init__(module_name=module_name, core_role="state", section_size=max(320, section_size), local_depth=0, overlap_ratio=overlap_ratio, pyramid_basis="2d", recurrent_steps=recurrent_steps, bridge=bridge, circuit=circuit, allow_llm=allow_llm)`.
- **Structured State Fields:**
  - `state_node_id: str = f"@rcg/ops/{module_name}/state"`
  - `active_node_refs: List[str]` (deduplicated `@rcg/...` IDs currently in focus)
  - `open_work_refs: List[str]` (unfinished `@rcg/...` work items)
  - `open_conflict_refs: List[str]` (active `@rcg/conflict/...` disputes)
  - `budget_counters: Dict[str, int]` (`step_count`, `retry_count`, `max_retries`, `gpu_calls_used`)
- **Folder-Backed Methods:**
  1. `update_working_state`: applies deterministic state deltas and commits Write-Before-Send into `@rcg/ops/<module_name>/state`.
  2. `digest_state_handles`: renders concise structured state text and runs the `local_depth=0` `2D` pyramid to produce 48-layer KV state handles.

## rcg_and_kv_invariants

- **Reference-Only State Store:** `active_node_refs`, `open_work_refs`, and `open_conflict_refs` accept strictly `@rcg/...` URIs—never raw source code or multi-kilobyte prompt dumps.
- **Monotonic Budget Tracking:** `budget_counters["step_count"]` and `budget_counters["gpu_calls_used"]` increment monotonically and never reset silently mid-run.

## edge_cases_and_failure_modes

- **Non-`@rcg/` Ref Passed to `update_working_state`:** Raises `ValueError` before mutating internal state or writing to the bridge.
- **Zero-LLM Mode (`allow_llm=False`):** `update_working_state` still persists `@rcg/ops/*` deterministically while `digest_state_handles` returns `None` cleanly with zero GPU calls.

## design

```yaml
bases:
- LosslessCore
inputs:
- name: module_name
  type: str
  description: Owning module name.
- name: section_size
  type: int
  default: 480
  description: Base section size clamped to >= 320.
- name: overlap_ratio
  type: float
  default: 0.5
  description: Overlap ratio passed to the 2D state pyramid.
- name: recurrent_steps
  type: int
  default: 4
  description: Recurrent thought steps per mix_batch op.
- name: bridge
  type: Any
  default: null
  description: Optional bound TwoRCGBridge.
- name: circuit
  type: Any
  default: null
  description: Optional bound ActiveRCGCircuit.
- name: allow_llm
  type: bool
  default: true
  description: False disables neural state digestion on zero-LLM modules.
sub_nodes:
- update_working_state
- digest_state_handles
```

Target: `Research/pyramid_graph_model/module_arch/trinity/state_core.py::StateCore`.
