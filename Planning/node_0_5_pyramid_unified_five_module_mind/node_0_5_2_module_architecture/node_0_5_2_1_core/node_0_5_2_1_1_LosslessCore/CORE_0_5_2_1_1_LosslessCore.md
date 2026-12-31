---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.core.LosslessCore
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: LosslessCore
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_1_core/node_0_5_2_1_1_LosslessCore/CORE_0_5_2_1_1_LosslessCore.md
super_node:
    name: core
    path: ../CORE_0_5_2_1_core.md
sub_nodes:
    - name: attach_front_door_and_gains
      path: node_0_5_2_1_1_0_attach_front_door_and_gains/CORE_0_5_2_1_1_0_attach_front_door_and_gains.md
    - name: commit_and_emit_refs
      path: node_0_5_2_1_1_1_commit_and_emit_refs/CORE_0_5_2_1_1_1_commit_and_emit_refs.md
---

# CORE 0_5_2_1_1 — LosslessCore

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.core.LosslessCore
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [core](../CORE_0_5_2_1_core.md)

## sub_nodes

- [attach_front_door_and_gains](node_0_5_2_1_1_0_attach_front_door_and_gains/CORE_0_5_2_1_1_0_attach_front_door_and_gains.md) — Validates an incoming `RCGReferenceEnvelope`, dereferences its `@rcg/...` IDs in `O(1)` via `TwoRCGBridge`, runs `<1 ms` front-door glossary/prior scanning, and computes 7-axis certainty `4D` `attention_gain_v1` weights.
- [commit_and_emit_refs](node_0_5_2_1_1_1_commit_and_emit_refs/CORE_0_5_2_1_1_1_commit_and_emit_refs.md) — Enforces Write-Before-Send by persisting newly created/updated nodes, 48-layer KV handles, and typed `RCGConnector` edges into `[0_5_0]` first, then constructing and validating a strict reference-only `RCGReferenceEnvelope`.

## definition

Standardized single-Core base class binding a `LosslessMultiBasisPyramid` to `TwoRCGBridge`, `ActiveRCGCircuit`, `RCGReferenceEnvelope` validation, front-door certainty gain attachment, and Write-Before-Send persistence.

## algorithm_and_behavior

- **Constructor (`__init__`):**
  - Validates `core_role in ("state", "context", "service")` and asserts lexical purity on `module_name`.
  - Resolves canonical identity via `resolve_module_identity(module_name)` and instantiates `self.pyramid = LosslessMultiBasisPyramid(...)` with `tag_prefix=f"{module_name}.{core_role}"`.
  - Stores optional bound hub references (`self.bridge`, `self.circuit`) and `self.allow_llm: bool = True` (set `False` on zero-LLM modules like `M4` and `M5`).
- **Folder-Backed Methods:**
  1. `attach_front_door_and_gains`: validates incoming `RCGReferenceEnvelope`, dereferences `@rcg/...` refs in `O(1)`, merges front-door scan results, and computes 7-axis certainty `4D` `attention_gain_v1` weights.
  2. `commit_and_emit_refs`: executes Write-Before-Send into `TwoRCGBridge` + `ActiveRCGCircuit` and returns a validated reference-only `RCGReferenceEnvelope`.

## rcg_and_kv_invariants

- **No Side-Channel Dict Bypass:** Internal handoffs must pass through `RCGReferenceEnvelope`; raw text/code/traceback keys trigger immediate `ValueError` in `assert_reference_only_envelope`.
- **Single-Core Reusability:** `StateCore`, `ContextCore`, and `ServiceCore` all inherit `LosslessCore`, eliminating duplicated front-door, certainty, or Write-Before-Send logic across modules.

## edge_cases_and_failure_modes

- **Invalid `core_role`:** Raises `ValueError` at initialization.
- **Unbound Bridge (`bridge is None`):** `attach_front_door_and_gains` operates cleanly in standalone unit-test mode without front-door lookups; `commit_and_emit_refs` raises `RuntimeError` if asked to persist nodes without a bound bridge.

## design

```yaml
inputs:
- name: module_name
  type: str
  description: Owning module name validated for lexical purity.
- name: core_role
  type: str
  description: 'Core specialization role: ''state'', ''context'', or ''service''.'
- name: section_size
  type: int
  default: 480
  description: Target character size for the underlying pyramid.
- name: local_depth
  type: int
  default: 0
  description: Local stride-1 pyramid depth (0 for State/Context/liaisons, >=1 for neural workers).
- name: overlap_ratio
  type: float
  default: 0.5
  description: Half-lapped section overlap ratio.
- name: pyramid_basis
  type: str
  default: 2d
  description: Multi-basis mode ('2d', 'block_3d', 'directed_3d', 'anchor_3d').
- name: recurrent_steps
  type: int
  default: 4
  description: Recurrent latent thought steps per mix_batch op.
- name: bridge
  type: Any
  default: null
  description: Optional bound TwoRCGBridge instance.
- name: circuit
  type: Any
  default: null
  description: Optional bound ActiveRCGCircuit instance.
- name: allow_llm
  type: bool
  default: true
  description: Guard flag; False strictly prohibits neural encode/mix calls.
raises:
- type: ValueError
  description: Raised if core_role is invalid or module_name fails lexical purity.
sub_nodes:
- attach_front_door_and_gains
- commit_and_emit_refs
```

Target: `Research/pyramid_graph_model/module_arch/core.py::LosslessCore`.
