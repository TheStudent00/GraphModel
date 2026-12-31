---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.LosslessTrinity
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: LosslessTrinity
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_2_service_core/node_0_5_2_2_2_1_LosslessTrinity/CORE_0_5_2_2_2_1_LosslessTrinity.md
super_node:
    name: service_core
    path: ../CORE_0_5_2_2_2_service_core.md
sub_nodes:
    - name: step
      path: node_0_5_2_2_2_1_0_step/CORE_0_5_2_2_2_1_0_step.md
---

# CORE 0_5_2_2_2_1 — LosslessTrinity

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.LosslessTrinity
- **level:** 5
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [service_core](../CORE_0_5_2_2_2_service_core.md)

## sub_nodes

- [step](node_0_5_2_2_2_1_0_step/CORE_0_5_2_2_2_1_0_step.md) — Orchestrates one complete 3-Core `Trinity` cycle: validates incoming `RCGReferenceEnvelope`, executes `<1 ms` front-door scanning, digests `StateCore`, gates `ContextCore` on-demand, runs `ServiceCore`, and returns handles plus telemetry.

## definition

Standardized 3-Core (`state: StateCore`, `context: ContextCore`, `service: ServiceCore`) module execution wrapper in 48-layer Latent-ese enforcing lexical purity, canonical module identity resolution, and dormant-until-needed context gating.

## algorithm_and_behavior

- **Constructor (`__init__`):**
  - Coerce `self.module_name = str(module_name)` and run `rcg_ee.assert_lexical_purity(self.module_name, context_label="LosslessTrinity.module_name")`.
  - Instantiate three specialized cores sharing `bridge`, `circuit`, `overlap_ratio`, `recurrent_steps`, and `allow_llm`:
    1. `self.state = StateCore(module_name=self.module_name, section_size=max(320, section_size), ...)` (`local_depth=0`, `2d`).
    2. `self.context = ContextCore(module_name=self.module_name, section_size=max(320, section_size), ...)` (`local_depth=0`, `2d`, dormant-until-needed).
    3. `self.service = ServiceCore(module_name=self.module_name, section_size=section_size, local_depth=local_depth, pyramid_basis=pyramid_basis, ...)`.
- **Backward Compatibility Aliases:** Expose `.pyramid` on each core and keep `self.state`, `self.context`, `self.service` attributes directly accessible so existing callers and tests interoperate seamlessly.
- **Folder-Backed Method:** `step` orchestrates one full `State -> Context (on-demand) -> Service` cycle.

## rcg_and_kv_invariants

- **Uniform Three-Core Symmetry:** Every neural module in `FiveModulePyramidMind` shares the exact same `LosslessTrinity` substrate, differing only in `module_name`, `local_depth`, `pyramid_basis`, and connected RCG neighborhood.
- **Zero-Local-Depth Liaisons:** `M2` liaisons instantiate `LosslessTrinity(..., local_depth=0, pyramid_basis="2d")` so all three cores run strictly at `local_depth == 0`.

## edge_cases_and_failure_modes

- **Banned Lexical Term in `module_name`:** Raises `ValueError` immediately inside `__init__`.
- **Invalid `pyramid_basis`:** Raises `ValueError` during `ServiceCore` construction.

## design

```yaml
inputs:
- name: module_name
  type: str
  description: Canonical module or liaison key (validated for lexical purity).
- name: section_size
  type: int
  default: 480
  description: Target character size for service sections (state/context clamped >= 320).
- name: local_depth
  type: int
  default: 1
  description: ServiceCore local depth (0 for liaisons, >=1 for neural workers).
- name: overlap_ratio
  type: float
  default: 0.5
  description: Half-lapped overlap ratio across all three cores.
- name: pyramid_basis
  type: str
  default: 2d
  description: ServiceCore pyramid basis ('2d', 'block_3d', 'directed_3d', 'anchor_3d').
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
  description: False enforces strict zero-LLM guard on all three cores.
raises:
- type: ValueError
  description: Raised if module_name fails lexical purity or pyramid_basis is unsupported.
sub_nodes:
- step
```

Target: `Research/pyramid_graph_model/module_arch/trinity/service_core.py::LosslessTrinity`.
