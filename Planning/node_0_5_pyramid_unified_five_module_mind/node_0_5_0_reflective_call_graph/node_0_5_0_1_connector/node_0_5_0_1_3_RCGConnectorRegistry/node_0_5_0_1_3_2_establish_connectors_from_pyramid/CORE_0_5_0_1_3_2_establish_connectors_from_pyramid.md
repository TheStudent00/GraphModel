---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.establish_connectors_from_pyramid
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: establish_connectors_from_pyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_3_RCGConnectorRegistry/node_0_5_0_1_3_2_establish_connectors_from_pyramid/CORE_0_5_0_1_3_2_establish_connectors_from_pyramid.md
super_node:
    name: RCGConnectorRegistry
    path: ../CORE_0_5_0_1_3_RCGConnectorRegistry.md
sub_nodes: []
---

# CORE 0_5_0_1_3_2 — establish_connectors_from_pyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.establish_connectors_from_pyramid
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [RCGConnectorRegistry](../CORE_0_5_0_1_3_RCGConnectorRegistry.md)

## sub_nodes

*(none — leaf node)*

## definition

Extracts weighted pairwise `ConnectorBinding` instances from `2D`/`3D` `LosslessPyramidResult` objects (`z0_grid_handles`, `leaf_handles`, `relevance_gains`) or explicit `(src, dst, score[, archetype])` interaction tuples, pruning weak pairs below `min_weight=0.05`.

## rcg_reads_and_writes

- **Reads:** `pyramid_result_or_pairs`, `src_node_ids`, `dst_node_ids`, handle `sig64` vectors and `attention_gain` scalars, and `relevance_gains` dicts.
- **Writes:** Calls `self.bind(...)` for every surviving pair with `score >= min_weight`, returning the list of created/updated `ConnectorBinding` objects.

## algorithm_and_branching

1. Normalize `src_list = [str(s) for s in src_node_ids]`, `dst_list = [str(d) for d in dst_node_ids]`, `threshold = float(min_weight)`.
2. **Case 1 — Explicit Pair/Tuple Sequence (`isinstance(..., (list, tuple))`):** For each item of length >= 3, resolve integer indices against `src_list`/`dst_list` or coerce strings directly; take `arch = str(item[3])` if `len(item) >= 4` else `default_archetype`. Skip if `score < threshold`, else append `self.bind(...)`.
3. **Case 2 — `LosslessPyramidResult`-like Object:** Extract `handles_raw` (`z0_grid_handles` or `leaf_handles`) and `gains_raw` (`relevance_gains`), populating `sig_by_node` and `gain_by_node`.
4. If `gains_raw` contains 2-tuple `(src_k, dst_k)` keys with `score >= threshold`, bind them directly and return early.
5. Otherwise compute pairwise cross-product `(s_id, d_id)` skipping self-loops (`s_id == d_id`): if both `s_sig` and `d_sig` exist, `score = max(0.0, _cosine_similarity(s_sig, d_sig)) * math.sqrt(max(0.0, s_gain) * max(0.0, d_gain))`; else `score = s_gain * d_gain`. Bind pairs where `score >= threshold`.

## edge_cases_and_invariants

- **Zero-Norm Cosine Safety:** `_cosine_similarity` returns `0.0` for empty, mismatched-length, or zero-norm (`<= 1e-12`) vectors so `ZeroDivisionError` is impossible.
- **Self-Loop Suppression:** Case 2 skips `s_id == d_id` so nodes do not bind `produces_input_for_conode` to themselves.
- **Negative Gain Clamp:** `max(0.0, s_gain) * max(0.0, d_gain)` prevents `math.sqrt` domain errors.

## design

```yaml
inputs:
  - name: "pyramid_result_or_pairs"
    type: "Any"
  - name: "src_node_ids"
    type: "Sequence[str]"
  - name: "dst_node_ids"
    type: "Sequence[str]"
  - name: "default_archetype"
    type: "str"
    default: "produces_input_for_conode"
  - name: "commit_epoch"
    type: "str"
    default: ""
  - name: "min_weight"
    type: "float"
    default: 0.05
outputs:
  - name: "return"
    type: "List[ConnectorBinding]"
```

```python
def establish_connectors_from_pyramid(
    self,
    pyramid_result_or_pairs: Any,
    *,
    src_node_ids: Sequence[str],
    dst_node_ids: Sequence[str],
    default_archetype: str = "produces_input_for_conode",
    commit_epoch: str = "",
    min_weight: float = 0.05,
) -> List[ConnectorBinding]:
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
