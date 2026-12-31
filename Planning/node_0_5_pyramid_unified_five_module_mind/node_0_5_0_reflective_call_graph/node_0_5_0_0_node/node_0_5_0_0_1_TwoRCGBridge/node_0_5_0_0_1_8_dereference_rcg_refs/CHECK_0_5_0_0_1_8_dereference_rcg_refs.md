---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.dereference_rcg_refs.check
---

# CHECK 0_5_0_0_1_8 — dereference_rcg_refs

1. Verify `dereference_rcg_refs` resolves an `RCGReferenceEnvelope` with `gpu_encodes_used == 0` and `0` calls to `backend.encode_batch` / `backend.mix_batch`.
2. Verify resolved slice contains live 48-layer `RCG 2` `latent_ids`, `1`-hop `co-node`/`sub_node` `neighborhoods`, `[0_5_0_3]` `4D` `attention_gain_v1` `latent_gains`, and `[0_5_0_2]` propagated `received_context`.
3. Verify unregistered `@rcg/...` URIs appear in `missing_refs` and falsified nodes are quarantined in `falsified_refs` without entering `latent_ids`.
