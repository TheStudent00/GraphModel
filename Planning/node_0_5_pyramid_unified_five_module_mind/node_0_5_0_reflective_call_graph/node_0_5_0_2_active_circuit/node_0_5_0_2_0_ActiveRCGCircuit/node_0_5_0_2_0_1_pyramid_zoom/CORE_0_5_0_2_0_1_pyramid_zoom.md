---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.pyramid_zoom
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: pyramid_zoom
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_2_active_circuit/node_0_5_0_2_0_ActiveRCGCircuit/node_0_5_0_2_0_1_pyramid_zoom/CORE_0_5_0_2_0_1_pyramid_zoom.md
super_node:
    name: ActiveRCGCircuit
    path: ../CORE_0_5_0_2_0_ActiveRCGCircuit.md
sub_nodes: []
---

# CORE 0_5_0_2_0_1 — pyramid_zoom

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.pyramid_zoom
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ActiveRCGCircuit](../CORE_0_5_0_2_0_ActiveRCGCircuit.md)

## sub_nodes

*(none — leaf node)*

## definition

Coarse-to-fine beam search over lightweight `WarmHeader`s (`key_sig64`, `mismatch_tension`, `certainty`, and BFS `_hop_distances(seed_node_ids, max_hops)`), loading heavy deep payloads strictly for top-`beam_k` survivors plus sacred `Rung 0` exact-detail bypass nodes.

## rcg_reads_and_writes

- **Reads:** `self.headers` (`key_sig64`, `mismatch_tension`, `certainty`, `status`, `designation`, `is_sacred_rung0`), `self.edges`, and `self.projection_matrix`.
- **Writes:** Calls `_load_deep_for_node(nid)` (incrementing `_deep_loads_total` / `vault.deep_load_count`) only for `surviving_ids`, returning `(beam_headers, loaded_deep_payloads, zoom_stats)`.

## algorithm_and_branching

1. Compute 64-dim query vector `q_sig`: `compute_key_sig64(query_text_or_sig, self.projection_matrix)` if `str`, else `_l2_normalize(query_text_or_sig, dim=64)`.
2. Run undirected BFS `_hop_distances(seed_node_ids, max_hops=max_hops)` to get `hop_dist: Dict[str, int]`, and collect `direct_neighbors` within 1 edge of `seed_set`.
3. Scan all `WarmHeader`s (`headers_scanned += 1`): skip non-sacred falsified nodes (`hdr.status == 'falsified' and not hdr.is_sacred_rung0`). Score each candidate:
   `score = cosine_sim(q_sig, hdr.key_sig64) + 0.35 * hdr.mismatch_tension + 0.25 * edge_bonus + 0.20 * hdr.certainty`, where `edge_bonus = 1.0 / (1.0 + h_d)` if `h_d is not None` else `0.0`.
4. **Sacred Rung-0 Exact-Detail Bypass:** Append `nid` to `bypass_ids` whenever `hdr.is_sacred_rung0` and (`nid in seed_set` or `(hdr.designation == 'co_node' and nid in direct_neighbors)`).
5. Sort `scored` by `(-score, nid)`, keep top `max(1, int(beam_k))`, append any sorted `bypass_ids` not yet in `surviving_ids`, load deep payloads ONLY for `surviving_ids`, and compute `load_savings_pct`.

## edge_cases_and_invariants

- **Orthogonal Sacred Witness Survival:** Even when `cosine_sim(q_sig, hdr.key_sig64) == 0.0`, a sacred Rung-0 `co_node` 1-hop linked to a seed always enters `surviving_ids` via `bypass_ids`.
- **Zero Deep Loads for Pruned Nodes:** `vault.deep_load_count` delta equals `len(surviving_ids)` exactly.
- **Empty Circuit Guard:** If `headers_scanned == 0`, `load_savings_pct` returns `0.0` safely.

## design

```yaml
inputs:
  - name: "query_text_or_sig"
    type: "str | Sequence[float]"
  - name: "seed_node_ids"
    type: "Sequence[str]"
  - name: "beam_k"
    type: "int"
    default: 6
  - name: "max_hops"
    type: "int"
    default: 2
outputs:
  - name: "beam_headers"
    type: "List[WarmHeader]"
  - name: "loaded_deep_payloads"
    type: "Dict[str, List[Dict[str, Any]]]"
  - name: "zoom_stats"
    type: "Dict[str, Any]"
```

```python
def _hop_distances(self, seed_node_ids: Sequence[str], max_hops: int) -> Dict[str, int]: ...
def pyramid_zoom(
    self,
    query_text_or_sig: str | Sequence[float],
    seed_node_ids: Sequence[str],
    beam_k: int = 6,
    max_hops: int = 2,
) -> Tuple[List[WarmHeader], Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
```

Phase B target: `Research/pyramid_graph_model/rcg/active_circuit.py (compat: Research/proto_graph_model/active_rcg_circuit.py)`.
