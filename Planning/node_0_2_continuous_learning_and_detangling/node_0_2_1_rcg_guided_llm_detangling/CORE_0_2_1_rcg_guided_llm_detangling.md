---
id: graph_model.continuous_learning_and_detangling.rcg_guided_llm_detangling
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: rcg_guided_llm_detangling
    path: Planning/node_0_2_continuous_learning_and_detangling/node_0_2_1_rcg_guided_llm_detangling/CORE_0_2_1_rcg_guided_llm_detangling.md
super_node:
    name: continuous_learning_and_detangling
    path: ../CORE_0_2_continuous_learning_and_detangling.md
sub_nodes:
    - name: non_interacting_subspace_orthogonality_loss
      designation: code (function)
      in_file: true
    - name: provenance_jacobian_alignment_loss
      designation: code (function)
      in_file: true
---

# CORE 0_2_1 — rcg_guided_llm_detangling

## metadata

- **id:** graph_model.continuous_learning_and_detangling.rcg_guided_llm_detangling
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [continuous_learning_and_detangling](../CORE_0_2_continuous_learning_and_detangling.md)

## sub_nodes

- non_interacting_subspace_orthogonality_loss — code (function) *(has_core: false)*
- provenance_jacobian_alignment_loss — code (function) *(has_core: false)*

## definition

Sequences `RCG`-guided LLM detangling into read-only activation tracing, SVD subspace X-ray decomposition, and shadow-cloned structure alpha blending (`(1 - \alpha) f_orig(x) + \alpha f_detangled(x)`) so dense upper-layer latents factorize cleanly without jumping or invalidating `RCG` translators.

## three_phase_detangling_protocol

1. **Phase (a) — Read-Only Activation Tracing & Study:** Record activation trajectories across `Qwen2.5-Coder-14B` upper layers in strict read-only mode to map how `RCG` node concepts distribute across hidden subspaces prior to any parameter updates.
2. **Phase (b) — Analytical SVD X-Ray & Orthogonal Basis Extraction:** Compute SVD decompositions of activation covariance and per-branch Jacobian cross-terms across `RCG`-verified non-interacting slices to quantify tangling and derive orthogonal rotation/projection bases analytically before gradient descent begins.
3. **Phase (c) — Cloned-Structure Alpha Blending:** Clone the target upper-layer sub-structure into a shadow copy $f_{\text{detangled}}(x)$, optimize `non_interacting_subspace_orthogonality_loss` and `provenance_jacobian_alignment_loss` inside the shadow branch, and smoothly interpolate $(1 - \alpha) f_{\text{orig}}(x) + \alpha f_{\text{detangled}}(x)$ as $\alpha: 0 \to 1$ under `MindsEye` canary checks so the latent manifold evolves smoothly without breaking existing `RCG` translators.
