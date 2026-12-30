---
id: graph_model.module_cloning_and_specialization.fractal_module_clone_registry
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: fractal_module_clone_registry
    path: Planning/node_0_3_module_cloning_and_specialization/node_0_3_0_fractal_module_clone_registry/CORE_0_3_0_fractal_module_clone_registry.md
super_node:
    name: module_cloning_and_specialization
    path: ../CORE_0_3_module_cloning_and_specialization.md
sub_nodes:
    - name: fork_specialist_clone
      designation: code (method)
      in_file: true
    - name: detect_specialization_split_trigger
      designation: code (method)
      in_file: true
---

# CORE 0_3_0 — fractal_module_clone_registry

## metadata

- **id:** graph_model.module_cloning_and_specialization.fractal_module_clone_registry
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [module_cloning_and_specialization](../CORE_0_3_module_cloning_and_specialization.md)

## sub_nodes

- fork_specialist_clone — code (method) *(has_core: false)*
- detect_specialization_split_trigger — code (method) *(has_core: false)*

## definition

Level-invariant module-cloning registry allowing specialization at either top-level `Module` altitude or sub-module altitude while storing deviating clones as compact hierarchical diff trees ($\Theta_{\text{base}} + \Delta_{\text{module}} + \delta_{\text{sub\_specialist}}$) above one resident `Qwen2.5-Coder-14B` base model.

## hierarchical_diff_storage

1. **Tree-Structured Parameter Addressing:** `fork_specialist_clone` registers every `derived_clone` as a sparse residual node $\delta_{\text{sub\_specialist}}$ anchored to its `ancestor_module` basis $\Delta_{\text{module}}$ and the single shared `14B` base $\Theta_{\text{base}}$, never duplicating dense base parameters.
2. **Bounded VRAM & Disk Footprint:** When `detect_specialization_split_trigger` spawns new `co-node` (`peer_clone`) specialists, the registry tracks hierarchical diff lineage and triggers super-module basis consolidation so dozens of active specialist clones remain compact in GPU VRAM and on disk.
