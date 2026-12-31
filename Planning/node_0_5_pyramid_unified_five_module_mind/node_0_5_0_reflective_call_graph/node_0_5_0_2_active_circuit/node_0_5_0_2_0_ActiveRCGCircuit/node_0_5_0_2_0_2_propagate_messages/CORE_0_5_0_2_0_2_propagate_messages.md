---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.propagate_messages
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: propagate_messages
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_2_active_circuit/node_0_5_0_2_0_ActiveRCGCircuit/node_0_5_0_2_0_2_propagate_messages/CORE_0_5_0_2_0_2_propagate_messages.md
super_node:
    name: ActiveRCGCircuit
    path: ../CORE_0_5_0_2_0_ActiveRCGCircuit.md
sub_nodes: []
---

# CORE 0_5_0_2_0_2 — propagate_messages

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.propagate_messages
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

Executes multi-round (`rounds=2`) certainty-modulated directional and relational message passing from `active_seed_ids` (within `max_hops=2`) into neighbor `circuit.received_context` buffers (`_ensure_ctx`, `_append_unique`), while strictly blocking falsified nodes from propagating positive beliefs.

## rcg_reads_and_writes

- **Reads:** `self.headers` (`status`, `certainty`, `mismatch_tension`, `metadata` keys `callable_profiles`, `verified_signature`, `partial_sub_nodes`, `contracts`, `negative_constraints`) and `self.edges`.
- **Writes:** Populates `self.received_context[nid]` (`inherited_callable_profiles`, `inherited_negatives`, `inherited_contracts`, `inherited_partials`, `tension_delta`, `source_nodes`), updates `WarmHeader.certainty` and `WarmHeader.mismatch_tension`, and invokes `self.maybe_differentiate(nid)`.

## algorithm_and_branching

1. Determine `active_nodes`: if `active_seed_ids is not None`, compute BFS neighborhood via `self._hop_distances(active_seed_ids, max_hops=max_hops)`; else include all `self.headers.keys()`.
2. Repeat for `max(1, int(rounds))` rounds, resetting `round_deltas = {}` each round, filtering edges where both endpoints lie in `active_nodes`:
   - **Branch A (`sub_node_of` or `calls`):** Orient `up_src -> up_dst` (`src -> dst` for `sub_node_of`, `dst -> src` for `calls`). **Positive-Belief Gate:** Only if `up_src.status != 'falsified'`, propagate upward `callable_profiles`, `verified_signature` (when `up_src.status == 'solved'`), and `partial_sub_nodes` into `up_dst`'s `received_context`, and if `up_src.status == 'solved' and up_dst.status != 'falsified'`, boost `up_dst.certainty = min(0.94, round(up_dst.certainty + min(0.05, 0.04 * edge.weight * up_src.certainty), 6))`. Downward: propagate `up_dst` `contracts` into `up_src` `inherited_contracts`, and if `up_dst.mismatch_tension > 0.15`, accumulate `round_deltas[up_src] = max(..., round(0.25 * edge.weight * up_dst.mismatch_tension, 6))`.
   - **Branch B (`co_node_of` or `falsifies`):** Propagate `negative_constraints` laterally (`src <-> dst` for `co_node_of`; directed `src -> dst` only for `falsifies`), appending `{kind: 'falsifies_edge', source_node, reason}` and accumulating `round_deltas[dst] = max(..., round(0.30 * edge.weight, 6))` for `falsifies`.
   - **Branch C (`verifies`):** If `src.status != 'falsified' and src.certainty >= 0.8 and dst.status != 'falsified'`, promote `dst.certainty = min(0.95, round(max(dst.certainty, 0.85 * src.certainty), 6))`.
3. Commit `round_deltas` onto non-sacred `WarmHeader.mismatch_tension` (`min(1.0, ...)`), increment `received_context[nid]['tension_delta']`, and call `self.maybe_differentiate(nid)`.

## edge_cases_and_invariants

- **Falsified Positive-Belief Block:** A node with `status == 'falsified'` never emits upward `callable_profiles`, `verified_signature` promotions, `verifies` boosts, or positive `certainty` updates into neighbors.
- **Island Isolation:** Unconnected nodes outside `max_hops` from `active_seed_ids` never enter `active_nodes` or `self.received_context`.
- **Deduplicated Buffers:** `_append_unique` prevents duplicate profile, negative, contract, or partial entries across `rounds >= 2`.

## design

```yaml
inputs:
  - name: "rounds"
    type: "int"
    default: 2
  - name: "active_seed_ids"
    type: "Optional[Sequence[str]]"
    default: null
  - name: "max_hops"
    type: "int"
    default: 2
outputs:
  - name: "return"
    type: "Dict[str, Any]"
```

```python
def _ensure_ctx(self, node_id: str) -> Dict[str, Any]: ...
@staticmethod
def _append_unique(target: List[Any], items: Iterable[Any]) -> int: ...
def propagate_messages(
    self,
    rounds: int = 2,
    active_seed_ids: Optional[Sequence[str]] = None,
    max_hops: int = 2,
) -> Dict[str, Any]:
```

Phase B target: `Research/pyramid_graph_model/rcg/active_circuit.py (compat: Research/proto_graph_model/active_rcg_circuit.py)`.
