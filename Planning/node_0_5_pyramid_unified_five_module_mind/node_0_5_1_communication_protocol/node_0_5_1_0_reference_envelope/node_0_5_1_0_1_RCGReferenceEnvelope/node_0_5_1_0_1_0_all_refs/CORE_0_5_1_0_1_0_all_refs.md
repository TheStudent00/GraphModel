---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.all_refs
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: all_refs
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_1_RCGReferenceEnvelope/node_0_5_1_0_1_0_all_refs/CORE_0_5_1_0_1_0_all_refs.md
super_node:
    name: RCGReferenceEnvelope
    path: ../CORE_0_5_1_0_1_RCGReferenceEnvelope.md
sub_nodes: []
---

# CORE 0_5_1_0_1_0 — all_refs

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.all_refs
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [RCGReferenceEnvelope](../CORE_0_5_1_0_1_RCGReferenceEnvelope.md)

## sub_nodes

*(none yet)*

## definition

Returns the deterministic, deduplicated, insertion-ordered tuple of all `@rcg/...` node URIs carried by this `RCGReferenceEnvelope` for `O(1)` Hub dereferencing.

## algorithm_steps

1. Initialize an ordered list `ordered: List[str] = [self.target_ref]`.
2. Extend with every URI in `self.ref_ids`.
3. If `include_control` is `True` and `self.control_ref` is not `None`, append `self.control_ref`.
4. If `include_endpoints` is `True`, append `self.sender_ref` and `self.receiver_ref`.
5. Deduplicate while preserving first-seen order via `tuple(dict.fromkeys(ordered))` and return.

## edge_cases_and_invariants

- `self.target_ref` is ALWAYS element `0` of the returned tuple so `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) anchors the primary target first.
- Pure, side-effect-free, `O(|ref_ids|)` in memory, zero GPU/LLM calls.

## design

```yaml
inputs:
  - name: self
    type: RCGReferenceEnvelope
    description: "Immutable reference envelope instance."
  - name: include_control
    type: bool
    default: "True"
    kw_only: true
    description: "When True, appends control_ref (@rcg/ops/*) if present."
  - name: include_endpoints
    type: bool
    default: "False"
    kw_only: true
    description: "When True, also appends sender_ref and receiver_ref module URIs."
outputs:
  name: rcg_uris
  type: Tuple[str, ...]
  description: "Deduplicated, insertion-ordered tuple of @rcg/... URIs anchored by target_ref at index 0."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.dereference_envelope_bundle
    name: dereference_envelope_bundle
    contract: "Passes envelope.all_refs(include_control=True) straight into TwoRCGBridge.dereference_rcg_refs."
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (`RCGReferenceEnvelope.all_refs`).
