---
id: graph_model.module_cloning_and_specialization.fast_low_rank_specialist_transfer
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: fast_low_rank_specialist_transfer
    path: Planning/node_0_3_module_cloning_and_specialization/node_0_3_1_fast_low_rank_specialist_transfer/CORE_0_3_1_fast_low_rank_specialist_transfer.md
super_node:
    name: module_cloning_and_specialization
    path: ../CORE_0_3_module_cloning_and_specialization.md
sub_nodes:
    - name: fit_ia3_or_lowrank_specialist
      designation: code (function)
      in_file: true
    - name: benchmark_transfer_sample_curve
      designation: code (function)
      in_file: true
---

# CORE 0_3_1 — fast_low_rank_specialist_transfer

## metadata

- **id:** graph_model.module_cloning_and_specialization.fast_low_rank_specialist_transfer
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [module_cloning_and_specialization](../CORE_0_3_module_cloning_and_specialization.md)

## sub_nodes

- fit_ia3_or_lowrank_specialist — code (function) *(has_core: false)*
- benchmark_transfer_sample_curve — code (function) *(has_core: false)*

## definition

Exploits low intrinsic dimensionality and hierarchical SVD diffing across `co-node` specialist deltas ($\Theta_{\text{base}} + \Delta_{\text{module}} + \delta_{\text{sub\_specialist}}$) so cloned sub-modules internalize domain conventions rapidly while staying compact in VRAM and on disk.

## hierarchical_svd_basis_factorization

1. **Super-Module SVD Basis Extraction:** When multiple `co-node` (`peer_clone`) specialists diverge under a shared `ancestor_module`, SVD across their parameter deltas extracts a compact shared low-rank super-module basis $\Delta_{\text{module}}$ above $\Theta_{\text{base}}$.
2. **Sparse Residual Specialization:** `fit_ia3_or_lowrank_specialist` trains only the sparse residual delta $\delta_{\text{sub\_specialist}}$ on top of $\Theta_{\text{base}} + \Delta_{\text{module}}$, while `benchmark_transfer_sample_curve` verifies sample efficiency and per-clone parameter compression across dozens of specialist clones.
