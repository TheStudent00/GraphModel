---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.build_active_rcg2_context
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: build_active_rcg2_context
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_2_active_circuit/node_0_5_0_2_2_build_active_rcg2_context/CORE_0_5_0_2_2_build_active_rcg2_context.md
super_node:
    name: active_circuit
    path: ../CORE_0_5_0_2_active_circuit.md
sub_nodes: []
---

# CORE 0_5_0_2_2 — build_active_rcg2_context

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.build_active_rcg2_context
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [active_circuit](../CORE_0_5_0_2_active_circuit.md)

## sub_nodes

*(none — leaf node)*

## definition

Orchestrates `ActiveRCGCircuit.propagate_messages(rounds=2)` + `pyramid_zoom` + `[0_5_0_3]` 7-axis mechanical certainty `4D` `attention_gain_v1` mapping (`TwoRCGBridge.build_active_rcg2_context`), returning BOTH live 48-layer `RCG 2` KV handles/gains (`latent_ids`, `latent_gains`, `headers`, `prose_leaked: False`) AND non-empty propagated `circuit.received_context` consumed by `M3A`/`M3B`/`M3C`.

## rcg_reads_and_writes

- **Reads:** `self.circuit.headers`, `self.circuit.received_context`, `self.vault.headers`, `self.vault.content_cache`, `self.adapter.build_certainty_gated_kv_plan(...)`, `self._node_latent_ids`, optional `query_sig64`, and `evaluate_multi_axis_input_certainty` (`[0_5_0_3]`).
- **Writes:** Mutates `self.circuit.received_context` via `self.circuit.propagate_messages(rounds=2, ...)`; emits strictly latent-only `4D` KV handles/gains plus `received_context` snapshots.

## algorithm_and_branching

1. Filter `seed_ids = [nid for nid in focal_node_ids if nid in self.circuit.headers]`. If non-empty, run `self.circuit.propagate_messages(rounds=2, active_seed_ids=seed_ids)` and optional `pyramid_zoom` for selective neighborhood priming.
2. Build certainty-gated KV plan: `plan = self.adapter.build_certainty_gated_kv_plan(self.vault, focal_node_ids, native_server_gain_supported=True)` -> extract `latent_gains` and `latent_ids`.
3. For each `fid in focal_node_ids`: if `lid = self._node_latent_ids.get(fid)` is live (`self._is_handle_live(lid, backend)`) and absent from `latent_gains`, append `lid` and compute `tri_coupled_certainty(u, self.alpha, self.num_rungs).attention_gain`.
4. **Query-Similarity Modulation:** If `query_sig64 is not None`, scale each live `ent.latent_id` in `latent_gains` by `(1.0 + 0.35 * max(0.0, cosine_sim(query_sig64, hdr.key_sig64)))`.
5. **7-Axis Certainty & Propagated Context Harvest:** For each `nid in focal_node_ids` present in `self.vault.headers`, determine `v_rung0` (`verified_rung0`, `certainty_u >= 0.95`, `rung_band == 0`, or `chdr.is_sacred_rung0`), evaluate `evaluate_multi_axis_input_certainty('callable_profile' if v_rung0 else 'partial_sub_node', ...)`, collect `headers_meta` and `received_context = {nid: dict(self.circuit.received_context[nid]) for nid in focal_node_ids if nid in self.circuit.received_context}`.
6. Return `{'latent_ids': latent_ids, 'latent_gains': latent_gains, 'headers': headers_meta, 'received_context': received_context, 'prose_leaked': False}`.

## edge_cases_and_invariants

- **Zero Prose Leak:** `prose_leaked` is strictly `False`; raw prompt text is never placed in `latent_ids` or `latent_gains`.
- **Zero-Bypass `received_context` Delivery:** `M3A`, `M3B`, and `M3C` consume `received_context` directly alongside `latent_ids` and `latent_gains` whenever connected upstream/co-node facts exist.
- **Stale Handle Safety:** Unregistered or dead backend handles (`not _is_handle_live(lid, backend)`) are never appended to `latent_ids`.

## design

```yaml
inputs:
  - name: "focal_node_ids"
    type: "Sequence[str]"
  - name: "backend"
    type: "Any"
  - name: "query_sig64"
    type: "Optional[Sequence[float]]"
    default: null
outputs:
  - name: "return"
    type: "Dict[str, Any]"
```

```python
def build_active_rcg2_context(
    self,
    focal_node_ids: Sequence[str],
    backend: Any,
    query_sig64: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
```

Phase B target: `Research/pyramid_graph_model/rcg/active_circuit.py (compat: Research/pyramid_graph_model/two_rcg_bridge.py)`.
