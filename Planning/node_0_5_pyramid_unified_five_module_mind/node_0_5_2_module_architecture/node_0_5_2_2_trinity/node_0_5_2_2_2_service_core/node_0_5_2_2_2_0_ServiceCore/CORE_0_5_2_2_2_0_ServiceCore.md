---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.ServiceCore
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: ServiceCore
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_2_service_core/node_0_5_2_2_2_0_ServiceCore/CORE_0_5_2_2_2_0_ServiceCore.md
super_node:
    name: service_core
    path: ../CORE_0_5_2_2_2_service_core.md
sub_nodes:
    - name: execute_service_step
      path: node_0_5_2_2_2_0_0_execute_service_step/CORE_0_5_2_2_2_0_0_execute_service_step.md
---

# CORE 0_5_2_2_2_0 — ServiceCore

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.ServiceCore
- **level:** 5
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [service_core](../CORE_0_5_2_2_2_service_core.md)

## sub_nodes

- [execute_service_step](node_0_5_2_2_2_0_0_execute_service_step/CORE_0_5_2_2_2_0_0_execute_service_step.md) — Executes one multi-basis 48-layer KV Pyramid service pass conditioned on `StateCore` and activated `ContextCore` KV handles under canonical `V6`/`B3`/`E4b` templates, optionally committing outputs into `[0_5_0]` via Write-Before-Send.

## definition

Active neural-transformation subclass of `LosslessCore` executing configurable multi-basis (`2d` / `3d`) `LosslessMultiBasisPyramid` passes conditioned on `StateCore` and activated `ContextCore` handles, with strict zero-LLM guard.

## algorithm_and_behavior

- **Constructor (`__init__`):** Calls `super().__init__(module_name=module_name, core_role="service", section_size=section_size, local_depth=local_depth, overlap_ratio=overlap_ratio, pyramid_basis=pyramid_basis, recurrent_steps=recurrent_steps, bridge=bridge, circuit=circuit, allow_llm=allow_llm)`.
- **Liaison Local-Depth Rule:** `M2`'s three liaisons (`code_implementation_liaison`, `laboratory_liaison`, `final_delivery_liaison`) configure `ServiceCore` with `local_depth=0`, while neural workers (`M1`, `M3A`, `M3B`, `M3C`) use `local_depth >= 1` and `2d`/`3d` bases as needed.
- **Folder-Backed Method:** `execute_service_step` merges state/context KV handles, runs `self.pyramid.forward`, and optionally persists outputs via `commit_and_emit_refs`.

## rcg_and_kv_invariants

- **Hard Zero-LLM Guard:** If `self.allow_llm` is `False`, calling `execute_service_step` raises `RuntimeError("Zero-LLM module cannot invoke neural ServiceCore")` before touching `backend`.

## edge_cases_and_failure_modes

- **Dormant Context Core (`context_latent_ids == ()`):** Runs cleanly using only `state_latent_ids` and caller `prior_latent_ids` without injecting dummy handles.

## design

```yaml
bases:
- LosslessCore
inputs:
- name: module_name
  type: str
  description: Owning module or liaison name.
- name: section_size
  type: int
  default: 480
  description: Target character size per service section.
- name: local_depth
  type: int
  default: 1
  description: Stride-1 local depth (0 for M2 liaisons, >=1 for neural workers).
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
  description: Optional bound TwoRCGBridge.
- name: circuit
  type: Any
  default: null
  description: Optional bound ActiveRCGCircuit.
- name: allow_llm
  type: bool
  default: true
  description: False strictly blocks neural encode/mix calls.
sub_nodes:
- execute_service_step
```

Target: `Research/pyramid_graph_model/module_arch/trinity/service_core.py::ServiceCore`.
