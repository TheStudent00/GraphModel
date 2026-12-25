---
id: graph_model.active_rcg_intelligence.node_latent_translators.check
---

# CHECK — graph_model.active_rcg_intelligence.node_latent_translators

1. `NodeLatentTranslator.ingest_from_llm` and `project_to_kv_prefix` round-trip continuous hidden states into `48`-layer `past_key_values` prefix slots with zero English token decoding.
2. Adding or updating node $n_j$'s local low-rank translator produces exact `0.0` parameter/output perturbation on unedited sibling node $n_i$'s translator.
