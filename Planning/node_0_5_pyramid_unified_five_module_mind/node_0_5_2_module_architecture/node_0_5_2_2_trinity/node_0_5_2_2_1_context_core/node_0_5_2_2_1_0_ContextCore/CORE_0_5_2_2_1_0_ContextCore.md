---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core.ContextCore
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: ContextCore
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_1_context_core/node_0_5_2_2_1_0_ContextCore/CORE_0_5_2_2_1_0_ContextCore.md
super_node:
    name: context_core
    path: ../CORE_0_5_2_2_1_context_core.md
sub_nodes:
    - name: should_activate
      path: node_0_5_2_2_1_0_0_should_activate/CORE_0_5_2_2_1_0_0_should_activate.md
    - name: activate_rcg_context
      path: node_0_5_2_2_1_0_1_activate_rcg_context/CORE_0_5_2_2_1_0_1_activate_rcg_context.md
---

# CORE 0_5_2_2_1_0 — ContextCore

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core.ContextCore
- **level:** 5
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [context_core](../CORE_0_5_2_2_1_context_core.md)

## sub_nodes

- [should_activate](node_0_5_2_2_1_0_0_should_activate/CORE_0_5_2_2_1_0_0_should_activate.md) — Deterministic zero-GPU dormancy gate returning `True` only when non-trivial prior notes, propagated `circuit.received_context`, open conflict refs, or `1`-hop RCG neighborhood handles require surfacing.
- [activate_rcg_context](node_0_5_2_2_1_0_1_activate_rcg_context/CORE_0_5_2_2_1_0_1_activate_rcg_context.md) — Wakes `ContextCore` on demand to dereference focal `@rcg/...` neighborhoods and `circuit.received_context`, apply 7-axis certainty `4D` `attention_gain_v1` weights, and produce context KV handles via its `local_depth=0` `2D` pyramid.

## definition

Dormant-until-needed context subclass of `LosslessCore` (`local_depth=0`, `pyramid_basis='2d'`) that gates context pyramid execution via `should_activate` and surfaces certainty-weighted RCG neighborhoods and `circuit.received_context`.

## algorithm_and_behavior

- **Constructor (`__init__`):** Calls `super().__init__(module_name=module_name, core_role="context", section_size=max(320, section_size), local_depth=0, overlap_ratio=overlap_ratio, pyramid_basis="2d", recurrent_steps=recurrent_steps, bridge=bridge, circuit=circuit, allow_llm=allow_llm)`.
- **Dormancy State:** Tracks `self.is_dormant: bool = True` and `self.last_activated_refs: List[str] = []` so `M5` telemetry records exact dormancy bypass counts.
- **Folder-Backed Methods:**
  1. `should_activate`: deterministic zero-GPU predicate deciding whether context needs to wake for the current focal step.
  2. `activate_rcg_context`: wakes `ContextCore`, dereferences focal `@rcg/...` neighborhood + `circuit.received_context`, applies 7-axis certainty `4D` `attention_gain_v1` weighting, and digests context KV handles.

## rcg_and_kv_invariants

- **Zero Dormancy Leakage:** When dormant (`should_activate == False`), `ContextCore` emits empty context handles and `0` GPU calls—never feeding placeholder `"Context: active."` filler into GPU VRAM.
- **Propagated Context Consumption:** Explicitly pulls `ActiveRCGCircuit.received_context` for `target_ref`, closing the Phase A gap where propagated multi-hop context went unconsumed.

## edge_cases_and_failure_modes

- **Placeholder-Only `context_text` (`"Context: active."` or empty) with No RCG Signals:** Treated as dormant (`should_activate == False`) unless `force_activate=True` is requested for legacy parity tests.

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
  description: Overlap ratio passed to the 2D context pyramid.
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
  description: False prevents GPU calls on zero-LLM modules.
sub_nodes:
- should_activate
- activate_rcg_context
```

Target: `Research/pyramid_graph_model/module_arch/trinity/context_core.py::ContextCore`.
