---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_directional_association_axis
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: compute_directional_association_axis
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_4_compute_directional_association_axis/CORE_0_5_0_3_4_compute_directional_association_axis.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_4 — compute_directional_association_axis

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_directional_association_axis
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [certainty](../CORE_0_5_0_3_certainty.md)

## sub_nodes

*(none — leaf node)*

## definition

Axis 2 (`ASSOC`) deterministic evaluator computing graph-association support around `anchor_id = source_node_id or focal_node_id` over `ActiveRCGCircuit` edges (`sub_node_of`, `co_node_of`, `verifies`, `calls`, `depends_on`, `data_for`, plus `falsifies`). Detects falsified upstream 1-hop neighbors first (`FALSIFIED_UPSTREAM`), otherwise computes 1-hop (`hop_decay=0.82`) and 2-hop (`hop_decay**2`) support from solved/`Rung 0` neighbors.

## rcg_reads_and_writes

- **Reads:** `circuit.headers` (`status`, `certainty`, `is_sacred_rung0`) and `circuit.edges` (`src_id`, `dst_id`, `edge_type`) from `ActiveRCGCircuit` (`[0_5_0_2]`) and projected `RCGConnectorRegistry` bindings (`[0_5_0_1]`).
- **Writes:** Supplies `(assoc_u, assoc_tier)` to `evaluate_multi_axis_input_certainty` and `MultiAxisInputCertainty`.

## algorithm_and_branching

1. Set `anchor_id = str(source_node_id or focal_node_id or "").strip()`. If `circuit is None` or `not anchor_id`, return `(0.20, "ISOLATED_UNANCHORED")`.
2. Clamp `decay = max(0.1, min(0.99, float(hop_decay)))` (default `0.82`).
3. Build undirected adjacency `adj` across `("sub_node_of", "co_node_of", "verifies", "calls", "depends_on", "data_for", "falsifies")`; set `falsifiers_to_anchor = True` if any `falsifies` edge targets `anchor_id`.
4. Collect `one_hop = {nid for nid in adj.get(anchor_id, set()) if nid != anchor_id}`. If `not anchor_id.startswith("neg::")` and (`falsifiers_to_anchor` or any 1-hop neighbor has `status == "falsified"`), return `(round(max(0.0, min(1.0, base * 0.35)), 4), "FALSIFIED_UPSTREAM")` where `base = float(hdr.certainty) if hdr is not None else 0.50`.
5. Scan non-`neg::` 1-hop neighbors with `nh.is_sacred_rung0 or nh.status == "solved" or nh.certainty >= 0.88`: `c_val = max(float(nh.certainty), 0.95 if (nh.is_sacred_rung0 or nh.status == "solved") else 0.0)`. If `best_1hop >= 0.0`, `score = best_1hop * decay` (floored to `max(0.85, score)` if `best_1hop >= 0.95`), return `(round(min(1.0, score), 4), "1-HOP_VERIFIED_PREMISE")`.
6. Scan 2-hop neighbors (`nid2 != anchor_id`, `nid2 not in one_hop`, not `neg::`) with `nh2.certainty >= 0.85 or nh2.status == "solved"`: `c_val = max(float(nh2.certainty), 0.90 if nh2.status == "solved" else 0.0)`. If `best_2hop >= 0.0`, return `(round(min(1.0, best_2hop * (decay ** 2)), 4), "2-HOP_ANCHORED")`.
7. If `hdr is not None`, return `(round(max(0.0, min(1.0, float(hdr.certainty) * 0.45)), 4), "ISOLATED_UNANCHORED")`; else `(0.20, "ISOLATED_UNANCHORED")`.

## edge_cases_and_invariants

- **Negative-Node Exemption:** Nodes prefixed with `neg::` represent negative constraints themselves and are skipped when checking 1-hop/2-hop constructive verification or `FALSIFIED_UPSTREAM` discounting.
- **Cycle Safety:** `two_hop` excludes `anchor_id` and `one_hop` so cyclic `co_node_of` / `calls` edges terminate in finite set lookups.
- **Null Circuit Fallback:** Gracefully returns `(0.20, "ISOLATED_UNANCHORED")` when `circuit is None`.

## design

```yaml
decorator: null
inputs:
  - name: circuit
    type: Optional[ActiveRCGCircuit]
  - name: focal_node_id
    type: str
  - name: source_node_id
    type: str
    default: ""
  - name: hop_decay
    type: float
    default: 0.82
outputs:
  - name: assoc_u
    type: float
  - name: assoc_tier
    type: str
raises: []
co_nodes:
  - evaluate_multi_axis_input_certainty
  - compute_temporal_freshness_axis
sub_nodes: []
```

**Python Signature:**
```python
def compute_directional_association_axis(
    circuit: Optional[ActiveRCGCircuit],
    focal_node_id: str,
    source_node_id: str = "",
    *,
    hop_decay: float = 0.82,
) -> Tuple[float, str]:
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
