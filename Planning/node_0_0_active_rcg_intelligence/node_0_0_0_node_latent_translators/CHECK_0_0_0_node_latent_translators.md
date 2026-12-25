---
id: graph_model.active_rcg_intelligence.node_latent_translators.check
---

# CHECK — graph_model.active_rcg_intelligence.node_latent_translators

1. `NodeLatentTranslator.ingest_from_llm` and `project_to_kv_prefix` round-trip continuous hidden states into `48`-layer `past_key_values` prefix slots with zero English token decoding, while `TwoTierLatentVault` serves repeat content hashes in `0` backend calls.
2. Copy-on-Write differentiation keeps default nodes on `shared_code_archetype` until mismatch threshold is crossed and produces exact `0.0` parameter/output perturbation on unedited `co-node` $n_i$'s translator.
