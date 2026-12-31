---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.dereference_rcg_refs
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: dereference_rcg_refs
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/node_0_5_0_0_1_8_dereference_rcg_refs/CORE_0_5_0_0_1_8_dereference_rcg_refs.md
super_node:
    name: TwoRCGBridge
    path: ../CORE_0_5_0_0_1_TwoRCGBridge.md
sub_nodes: []
---

# CORE 0_5_0_0_1_8 — dereference_rcg_refs

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.dereference_rcg_refs
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [TwoRCGBridge](../CORE_0_5_0_0_1_TwoRCGBridge.md)

## sub_nodes

*(none — leaf node)*

## definition

Horizon-2 Phase B `O(1)` in-memory Reference-Only Dereference-on-Read resolver paired with `dereference_and_validation` (`[0_5_1_1]`). Resolves `RCGReferenceEnvelope` `@rcg/...` URIs (or explicit `ref_ids`) using strictly `O(1)` dictionary lookups (`0` GPU `encode_batch`/`mix_batch` calls) into live 48-layer `RCG 2` KV handles, `1`-hop `co-node`/`sub_node`/`super_node` neighborhoods and typed `RCGConnector` bindings, `[0_5_0_3]` 7-signal certainty `4D` `attention_gain_v1` weights, and `[0_5_0_2]` multi-hop propagated `circuit.received_context`.

## rcg_reads_and_writes

- **Reads:** `envelope_or_refs` (`RCGReferenceEnvelope` carrying `target_ref`, `ref_ids`, `control_ref`, or a `Sequence[str]` of `@rcg/...` URIs), `self.vault.headers`, `self.vault.content_cache`, `self._node_latent_ids`, `self.circuit.headers`, `self.circuit.edges`, `self.circuit.received_context`, `self.connector_registry`, `self.epistemic.nodes`, and `self._is_handle_live(..., backend)`.
- **Writes:** None (strictly read-only `O(1)` dereference; zero vault writes and zero GPU encode calls).

## algorithm_and_branching

1. **Normalize Reference List:** Accept either an `RCGReferenceEnvelope` (collecting `[envelope.target_ref, *envelope.ref_ids]` plus optional `envelope.control_ref`) or an explicit `Sequence[str]` of `@rcg/...` IDs. Deduplicate preserving order (`ordered_refs`).
2. **Zero-GPU `O(1)` Header & Handle Lookup:** For each `ref_id` in `ordered_refs`, perform `O(1)` dict lookups into `self.vault.headers.get(ref_id)`, `self.circuit.headers.get(ref_id)`, and `self.epistemic.nodes.get(ref_id)`. If absent from all three, append to `missing_refs` and continue. If `hdr.falsified` (and `include_falsified=False`), record in `falsified_refs` without attaching its KV handle.
3. **Collect Live `RCG 2` Handles & 1-Hop Neighborhoods:** Collect live `latent_id`s from `self._node_latent_ids.get(ref_id)` and `vhdr.stack_entry_hashes` (verifying `self._is_handle_live(lid, backend)` when `backend is not None`). Expand `1`-hop neighborhood sets from `vhdr.super_node_id`, `vhdr.sub_node_ids`, `vhdr.co_node_ids`, and adjacent `self.connector_registry` bindings (`sub_node_of`, `co_node_of`, `data_for`, `blames_sub_node`, `m3b_vs_m3c_conflict`).
4. **Compute 7-Signal `4D` `attention_gain_v1` Weights & Multi-Hop `received_context`:** Evaluate `evaluate_multi_axis_input_certainty` (`[0_5_0_3]`) / `tri_coupled_certainty` for each resolved reference and its `1`-hop neighbors to compute `latent_gains[lid]` (`0.25 + 1.75 * certainty_f`, matching `attention_gain_v1` additive log-gain scaling). Pull pre-propagated `self.circuit.received_context.get(ref_id, {})` (`[0_5_0_2]`) without triggering GPU encodes.
5. **Return Dereferenced Slice:** Return `{'resolved_refs', 'missing_refs', 'falsified_refs', 'latent_ids', 'latent_gains', 'neighborhoods', 'received_context', 'certainty_profiles', 'gpu_encodes_used': 0}`.

## edge_cases_and_invariants

- **Strict `0`-GPU Invariant:** `dereference_rcg_refs` NEVER calls `backend.encode_batch` or `backend.mix_batch`; missing handles remain missing or unresolved rather than triggering hidden encodes.
- **Write-Before-Send Enforcement:** Unregistered `@rcg/...` URIs appear deterministically in `missing_refs`, exposing Write-Before-Send violations at module boundaries.
- **Falsification Quarantine:** Falsified nodes are isolated into `falsified_refs` so broken hypotheses cannot re-enter active `latent_ids`.

## design

```yaml
inputs:
  - name: envelope_or_refs
    type: Any
    kind: positional_or_keyword
    description: "RCGReferenceEnvelope instance or Sequence[str] of @rcg/... node IDs."
  - name: backend
    type: Any
    default: null
    kind: positional_or_keyword
    description: "Optional latent backend used strictly for _is_handle_live checks (0 encode calls)."
  - name: include_1hop_neighbors
    type: bool
    default: true
    kw_only: true
    kind: kw_only
    description: "Whether to include 1-hop super_node, sub_node, and co-node neighborhood metadata."
  - name: include_falsified
    type: bool
    default: false
    kw_only: true
    kind: kw_only
    description: "If true, include falsified node headers in falsified_refs metadata without live KV injection."
outputs:
  name: dereferenced
  type: Dict[str, Any]
  description: "Dict {resolved_refs, missing_refs, falsified_refs, latent_ids, latent_gains, neighborhoods, received_context, certainty_profiles, gpu_encodes_used}."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation
    name: dereference_and_validation
    contract: "Validates RCGReferenceEnvelope and routes target_ref/ref_ids into dereference_rcg_refs."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Supplies pre-propagated circuit.received_context and WarmHeader neighborhoods."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
    name: certainty
    contract: "Supplies 7-axis certainty and 4D attention_gain_v1 weights."
```

```python
def dereference_rcg_refs(
    self,
    envelope_or_refs: Any,
    backend: Any = None,
    *,
    include_1hop_neighbors: bool = True,
    include_falsified: bool = False,
) -> Dict[str, Any]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
