---
id: graph_model.active_rcg_intelligence
level: 1
status: draft
settled_by: project-lead
supersedes: null
designation: code (package)
node:
    name: active_rcg_intelligence
    path: Planning/node_0_0_active_rcg_intelligence/CORE_0_0_active_rcg_intelligence.md
super_node:
    name: graph_model
    path: ../CORE_0.md
sub_nodes:
    - name: node_latent_translators
      path: node_0_0_0_node_latent_translators/CORE_0_0_0_node_latent_translators.md
    - name: directional_relational_message_passing
      path: node_0_0_1_directional_relational_message_passing/CORE_0_0_1_directional_relational_message_passing.md
    - name: tri_coupled_certainty_expression
      path: node_0_0_2_tri_coupled_certainty_expression/CORE_0_0_2_tri_coupled_certainty_expression.md
---

# CORE 0_0 — active_rcg_intelligence

## metadata

- **id:** graph_model.active_rcg_intelligence
- **level:** 1
- **status:** draft
- **designation:** code (package)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [graph_model](../CORE_0.md)

## sub_nodes

- [node_latent_translators](node_0_0_0_node_latent_translators/CORE_0_0_0_node_latent_translators.md) — Two-Tier Node Vault and Copy-on-Write translator architecture giving every persistent `RCG` node $n_i$ a compact `WarmHeader` (`key_sig64`, certainty state, mismatch tension, archetype pointer) paired with an append-only, SHA-256 cached `DeepStackEntry` KV-latent store (`kv_snapshots/`).
- [directional_relational_message_passing](node_0_0_1_directional_relational_message_passing/CORE_0_0_1_directional_relational_message_passing.md) — Typed relational and directional message-passing layer (`RCGActiveSubgraphCircuit`) coupled with Coarse-to-Fine Pyramid Zoom over `WarmHeader` signatures (`cosine_sim + mismatch_tension + edge_bonus`) so deep KV payloads load only for beam-surviving `node`s.
- [tri_coupled_certainty_expression](node_0_0_2_tri_coupled_certainty_expression/CORE_0_0_2_tri_coupled_certainty_expression.md) — Couples `rcg_epistemic_engine.py`'s non-LLM statistical certainty and blast-radius quantities directly to neural attention dynamics and per-node gradient plasticity along a smooth, strictly monotonic differentiable certainty continuum rather than passive metadata or hard step jumps.

## definition

Transforms `RCG` (`rcg_epistemic_engine.py` + `latent_engine_lossless.py`) from a passive KV-cache store into an active graph intelligence circuit whose nodes own local learnable translators and whose directional/relational connectors execute multi-step predictive and credit-routing message passing.
