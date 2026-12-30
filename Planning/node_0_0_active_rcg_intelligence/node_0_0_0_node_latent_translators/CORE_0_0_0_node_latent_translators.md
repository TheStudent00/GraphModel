---
id: graph_model.active_rcg_intelligence.node_latent_translators
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: node_latent_translators
    path: Planning/node_0_0_active_rcg_intelligence/node_0_0_0_node_latent_translators/CORE_0_0_0_node_latent_translators.md
super_node:
    name: active_rcg_intelligence
    path: ../CORE_0_0_active_rcg_intelligence.md
sub_nodes:
    - name: ingest_from_llm
      designation: code (method)
      in_file: true
    - name: project_to_kv_prefix
      designation: code (method)
      in_file: true
    - name: emit_solver_trim_logits
      designation: code (method)
      in_file: true
---

# CORE 0_0_0 — node_latent_translators

## metadata

- **id:** graph_model.active_rcg_intelligence.node_latent_translators
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [active_rcg_intelligence](../CORE_0_0_active_rcg_intelligence.md)

## sub_nodes

- ingest_from_llm — code (method) *(has_core: false)*
- project_to_kv_prefix — code (method) *(has_core: false)*
- emit_solver_trim_logits — code (method) *(has_core: false)*

## definition

Two-Tier Node Vault and Copy-on-Write translator architecture giving every persistent `RCG` node $n_i$ a compact `WarmHeader` (`key_sig64`, certainty state, mismatch tension, archetype pointer) paired with an append-only, SHA-256 cached `DeepStackEntry` KV-latent store (`kv_snapshots/`). New nodes default to a shared archetype (`shared_code_archetype`, zero per-node adapter allocation) and undergo Copy-on-Write differentiation (`private_adapter::<node_id>`, low-rank $d \to r_{\text{node}} \to d_{\text{rcg}}$, $r_{\text{node}} \in \{16, 32\}$ over a shared frozen orthogonal basis) only when persistent mismatch count or tension crosses threshold, projecting surviving entries into multi-layer KV-prefix slots without perturbing unrelated `co-node`s.
