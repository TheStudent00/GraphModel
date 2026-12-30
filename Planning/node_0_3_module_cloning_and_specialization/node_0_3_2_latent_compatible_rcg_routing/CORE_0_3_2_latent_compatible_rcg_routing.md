---
id: graph_model.module_cloning_and_specialization.latent_compatible_rcg_routing
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: latent_compatible_rcg_routing
    path: Planning/node_0_3_module_cloning_and_specialization/node_0_3_2_latent_compatible_rcg_routing/CORE_0_3_2_latent_compatible_rcg_routing.md
super_node:
    name: module_cloning_and_specialization
    path: ../CORE_0_3_module_cloning_and_specialization.md
sub_nodes:
    - name: anchor_shared_rcg_boundary_space
      designation: code (function)
      in_file: true
    - name: route_by_specialist_snr_posterior
      designation: code (function)
      in_file: true
---

# CORE 0_3_2 — latent_compatible_rcg_routing

## metadata

- **id:** graph_model.module_cloning_and_specialization.latent_compatible_rcg_routing
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [module_cloning_and_specialization](../CORE_0_3_module_cloning_and_specialization.md)

## sub_nodes

- anchor_shared_rcg_boundary_space — code (function) *(has_core: false)*
- route_by_specialist_snr_posterior — code (function) *(has_core: false)*

## definition

Preserves one unified continuous-latent `RCG` language across an arbitrary tree of specialist module clones while routing sub-problems mechanically by verified domain `SNR` rather than heuristic prompt routing.
