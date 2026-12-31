---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_temporal_freshness_axis
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: compute_temporal_freshness_axis
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_9_compute_temporal_freshness_axis/CORE_0_5_0_3_9_compute_temporal_freshness_axis.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_9 — compute_temporal_freshness_axis

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_temporal_freshness_axis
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

Axis 7 (`FRESH`) deterministic evaluator checking whether an evidence item's `evidence_commit_sha` matches `current_commit_sha` and whether any upstream `co-node` contract mutated since verification (`upstream_contract_changed` or `WarmHeader.metadata` `contract_mutated_since_verify` / `upstream_contract_changed`), flagging stale nodes (`0.32`) for re-evaluation.

## rcg_reads_and_writes

- **Reads:** `TwoRCGBridge.current_commit_sha`, `ConnectorBinding.commit_epoch`, and `circuit.headers[source_node_id].metadata` (`contract_mutated_since_verify`, `upstream_contract_changed`, `verified_commit_sha`).
- **Writes:** Supplies `(freshness_u, freshness_tier)` to `evaluate_multi_axis_input_certainty`, triggering `[needs_reevaluation]` damping (`composite_u *= 0.45`, `gain <= 0.55`) when `STALE_UPSTREAM_CONTRACT_CHANGED`.

## algorithm_and_branching

1. Initialize `meta_mutated = False`, `meta_changed = False`, `meta_sha = ""`.
2. If `circuit is not None` and `source_node_id` is in `circuit.headers`, read `meta = dict(getattr(circuit.headers[source_node_id], "metadata", {}) or {})`, extracting `meta_mutated`, `meta_changed`, and `meta_sha = str(meta.get("verified_commit_sha") or "").strip()`.
3. Resolve `ev_sha = str(evidence_commit_sha or meta_sha).strip()` and `cur_sha = str(current_commit_sha or "").strip()`.
4. If `upstream_contract_changed or meta_changed or (ev_sha and cur_sha and ev_sha != cur_sha and meta_mutated)`: return `(0.32, "STALE_UPSTREAM_CONTRACT_CHANGED")`.
5. If `ev_sha and cur_sha and ev_sha != cur_sha`: return `(0.78, "PRIOR_COMMIT_UNMUTATED")`.
6. Otherwise return `(1.00, "FRESH_CURRENT_EPOCH")`.

## edge_cases_and_invariants

- **Unmutated Prior Commits:** When commit SHAs differ (`ev_sha != cur_sha`) but no contract mutation occurred (`meta_mutated=False`), certainty stays healthy at `(0.78, "PRIOR_COMMIT_UNMUTATED")` rather than falsely triggering stale invalidation.
- **Empty Commit SHAs:** If either `ev_sha` or `cur_sha` is empty and no mutation flag is set, returns `(1.00, "FRESH_CURRENT_EPOCH")` for backward compatibility with non-git unit circuits.

## design

```yaml
decorator: null
inputs:
  - name: evidence_commit_sha
    type: str
    default: ""
  - name: current_commit_sha
    type: str
    default: ""
  - name: upstream_contract_changed
    type: bool
    default: false
  - name: circuit
    type: Optional[ActiveRCGCircuit]
    default: null
  - name: source_node_id
    type: str
    default: ""
outputs:
  - name: freshness_u
    type: float
  - name: freshness_tier
    type: str
raises: []
co_nodes:
  - evaluate_multi_axis_input_certainty
  - compute_directional_association_axis
sub_nodes: []
```

**Python Signature:**
```python
def compute_temporal_freshness_axis(
    *,
    evidence_commit_sha: str = "",
    current_commit_sha: str = "",
    upstream_contract_changed: bool = False,
    circuit: Optional[ActiveRCGCircuit] = None,
    source_node_id: str = "",
) -> Tuple[float, str]:
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
