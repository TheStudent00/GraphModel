---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: service_core
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_2_service_core/CORE_0_5_2_2_2_service_core.md
super_node:
    name: trinity
    path: ../CORE_0_5_2_2_trinity.md
sub_nodes:
    - name: ServiceCore
      path: node_0_5_2_2_2_0_ServiceCore/CORE_0_5_2_2_2_0_ServiceCore.md
    - name: LosslessTrinity
      path: node_0_5_2_2_2_1_LosslessTrinity/CORE_0_5_2_2_2_1_LosslessTrinity.md
---

# CORE 0_5_2_2_2 — service_core

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [trinity](../CORE_0_5_2_2_trinity.md)

## sub_nodes

- [ServiceCore](node_0_5_2_2_2_0_ServiceCore/CORE_0_5_2_2_2_0_ServiceCore.md) — Active neural-transformation subclass of `LosslessCore` executing configurable multi-basis (`2d` / `3d`) `LosslessMultiBasisPyramid` passes conditioned on `StateCore` and activated `ContextCore` handles, with strict zero-LLM guard.
- [LosslessTrinity](node_0_5_2_2_2_1_LosslessTrinity/CORE_0_5_2_2_2_1_LosslessTrinity.md) — Standardized 3-Core (`state: StateCore`, `context: ContextCore`, `service: ServiceCore`) module execution wrapper in 48-layer Latent-ese enforcing lexical purity, canonical module identity resolution, and dormant-until-needed context gating.

## definition

The `Service` core and composite `LosslessTrinity` execution wrapper (`Research/pyramid_graph_model/module_arch/trinity/service_core.py`; compat `lossless_trinity_pyramid.py`). Couples `StateCore` (`[0_5_2_2_0]`), `ContextCore` (`[0_5_2_2_1]`), `LosslessCore` (`[0_5_2_1]`), and `LosslessMultiBasisPyramid` (`[0_5_2_0]`) to execute multi-basis `UP -> DOWN` and `3D` Pyramid passes and commit outputs into the Active `RCG`.

## service_core_contract

1. **Unified `Trinity` Execution Cycle:** `LosslessTrinity.step` updates/digests `StateCore`, conditionally wakes `ContextCore` via `should_activate`, invokes `ServiceCore.execute_service_step` over `LosslessMultiBasisPyramid` under canonical `V6`/`B3`/`E4b` templates, and commits resulting RCG nodes/edges via Write-Before-Send before emitting strictly `@rcg/...` references.
2. **Zero-LLM Enforcement:** Modules constructed with `allow_llm=False` (`M4`, `M5`, `certainty`, `belief_revision`) raise `RuntimeError` immediately if neural `ServiceCore.execute_service_step` is ever invoked.

## co_node_boundaries

- **Upstream Premises:** Composes `LosslessCore` (`[0_5_2_1_1]`), `StateCore` (`[0_5_2_2_0_0]`), `ContextCore` (`[0_5_2_2_1_0]`), and `LosslessMultiBasisPyramid` (`[0_5_2_0_6]`).
- **Co-Nodes:** Shared execution wrapper instantiated by `M1`, `M2` + its 3 `local_depth=0` liaisons, and `M3A`/`M3B`/`M3C` (`[0_5_4]`).

## design

```yaml
sub_nodes:
- ServiceCore
- LosslessTrinity
co_nodes:
- id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.state_core.StateCore
  name: StateCore
  contract: Provides structured working state handles and @rcg/ops/* control_ref.
- id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core.ContextCore
  name: ContextCore
  contract: Provides dormant-until-needed certainty-weighted RCG context handles.
```

Phase B target: `Research/pyramid_graph_model/module_arch/trinity/service_core.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
