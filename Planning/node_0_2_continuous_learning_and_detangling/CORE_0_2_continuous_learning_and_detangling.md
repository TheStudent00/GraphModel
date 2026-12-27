---
id: graph_model.continuous_learning_and_detangling
level: 1
status: draft
settled_by: project-lead
supersedes: null
designation: code (package)
node:
    name: continuous_learning_and_detangling
    path: Planning/node_0_2_continuous_learning_and_detangling/CORE_0_2_continuous_learning_and_detangling.md
super_node:
    name: graph_model
    path: ../CORE_0.md
sub_nodes:
    - name: sparse_subgraph_online_plasticity
      path: node_0_2_0_sparse_subgraph_online_plasticity/CORE_0_2_0_sparse_subgraph_online_plasticity.md
    - name: rcg_guided_llm_detangling
      path: node_0_2_1_rcg_guided_llm_detangling/CORE_0_2_1_rcg_guided_llm_detangling.md
    - name: mindseye_consolidation_custodian
      path: node_0_2_2_mindseye_consolidation_custodian/CORE_0_2_2_mindseye_consolidation_custodian.md
---

# CORE 0_2 — continuous_learning_and_detangling

## metadata

- **id:** graph_model.continuous_learning_and_detangling
- **level:** 1
- **status:** draft
- **designation:** code (package)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [graph_model](../CORE_0.md)

## sub_nodes

- [sparse_subgraph_online_plasticity](node_0_2_0_sparse_subgraph_online_plasticity/CORE_0_2_0_sparse_subgraph_online_plasticity.md) — Localized continuous-learning optimizer ensuring that online updates touch only the `0.1%–2%` of `RCG` nodes and connectors active on the current task, scaling plasticity inversely with verified certainty inertia.
- [rcg_guided_llm_detangling](node_0_2_1_rcg_guided_llm_detangling/CORE_0_2_1_rcg_guided_llm_detangling.md) — Sequences `RCG`-guided LLM detangling into read-only activation tracing, SVD subspace X-ray decomposition, and shadow-cloned structure alpha blending (`(1 - \alpha) f_orig(x) + \alpha f_detangled(x)`) so dense upper-layer latents factorize cleanly without jumping or invalidating `RCG` translators.
- [mindseye_consolidation_custodian](node_0_2_2_mindseye_consolidation_custodian/CORE_0_2_2_mindseye_consolidation_custodian.md) — Implements `MindsEye`'s periodic out-of-hot-loop custodianship over continuous weight plasticity and cloned-structure detangling alpha schedules ($\alpha: 0 \to 1$), guaranteeing monotonic retention of settled capabilities and `RCG` translator compatibility.

## definition

Realizes safe, controlled, always-on continuous learning by placing fast plasticity in the sparse `RCG` graph circuit first and sequencing `Qwen2.5-Coder-14B` cortex detangling through read-only tracing, SVD subspace X-ray decomposition, and canary-gated cloned-structure alpha blending.

## non_destructive_detangling_sequence

1. **Phase (a) — Read-Only Activation Tracing:** Map how `RCG` concepts distribute across `Qwen2.5-Coder-14B` internal activations without mutating weights.
2. **Phase (b) — Analytical SVD Subspace X-Ray:** Decompose activation covariance and per-branch Jacobian cross-terms via SVD to quantify tangling and compute orthogonal rotation/projection bases before any gradient updates.
3. **Phase (c) — Cloned-Structure Alpha Blending:** Clone target upper-layer sub-structures into a shadow copy $f_{\text{detangled}}(x)$ and smoothly blend $(1 - \alpha) f_{\text{orig}}(x) + \alpha f_{\text{detangled}}(x)$ as $\alpha: 0 \to 1$ under `MindsEye` canary gates so the latent landscape never jumps or invalidates existing `RCG` translators.
