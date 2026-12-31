---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.core.LosslessCore.attach_front_door_and_gains
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: attach_front_door_and_gains
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_1_core/node_0_5_2_1_1_LosslessCore/node_0_5_2_1_1_0_attach_front_door_and_gains/CORE_0_5_2_1_1_0_attach_front_door_and_gains.md
super_node:
    name: LosslessCore
    path: ../CORE_0_5_2_1_1_LosslessCore.md
sub_nodes: []
---

# CORE 0_5_2_1_1_0 — attach_front_door_and_gains

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.core.LosslessCore.attach_front_door_and_gains
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [LosslessCore](../CORE_0_5_2_1_1_LosslessCore.md)

## sub_nodes

*(none — leaf node)*

## definition

Validates an incoming `RCGReferenceEnvelope`, dereferences its `@rcg/...` IDs in `O(1)` via `TwoRCGBridge`, runs `<1 ms` front-door glossary/prior scanning, and computes 7-axis certainty `4D` `attention_gain_v1` weights.

## algorithm_and_behavior

1. **Envelope Guard:** When `envelope` is provided, immediately invoke `assert_reference_only_envelope(envelope)` (`[0_5_1_1]`) to guarantee strictly `@rcg/...` references with zero raw text/code/traceback leaks.
2. **`O(1)` Dereference-on-Read:** Collect unique `@rcg/...` IDs from `envelope.target_ref`, `envelope.ref_ids`, and optional `envelope.control_ref`. When `bridge` is bound, call `bridge.dereference_rcg_refs(ref_ids)` to retrieve live node metadata, cached `RCG 2` `latent_id`s, and scope/rung tags in `O(1)` memory lookup.
3. **`<1 ms` Front-Door Scanning & Idempotent Merge:** If `bridge` exposes `attach_core_front_door_context` and `focus_text` is non-empty, run the scanner with `exclude_node_ids`, `scope_node_id`, and `source_node_id`, then call `_merge_front_door_prior` to assemble deduplicated `prior_notes_block` and ordered `latent_ids`.
4. **7-Axis Certainty -> `4D` KV Gain Mapping:**
   - For each dereferenced node and matched prior note, evaluate `evaluate_multi_axis_input_certainty(...)` (`[0_5_0_3]`) over empirical proof, scope alignment, coverage, polarity, and freshness.
   - Map each certainty score through `certainty_to_attention_gain(...)` into `attention_gains[ref_id]` so `Rung 0` verified observations and in-scope glossary definitions amplify attention while stale, disputed, or out-of-scope priors damp cleanly.
5. **Return `CoreFrontDoorBundle`:** Package `resolved_refs`, `prior_notes_block`, `latent_ids`, `certainty_scores`, `attention_gains`, and `front_door_scan`.

## rcg_and_kv_invariants

- **Read-Only Certainty & Dereference:** Performs zero LLM calls and zero mutations to settled `Rung 0` RCG nodes.
- **Scope Isolation (`G3`):** Passes `scope_node_id` through to `attach_core_front_door_context` so narrower sub-node glossary definitions never overwrite project-wide `@rcg/global` terms.

## edge_cases_and_failure_modes

- **Raw-Payload Envelope Leak:** Raises `ValueError` immediately at step 1 via `assert_reference_only_envelope`.
- **Dangling `@rcg/...` Reference:** Logs unresolved ref IDs explicitly and raises `KeyError` when `strict_refs=True` (default in Phase B).

## design

```yaml
inputs:
- name: self
  type: LosslessCore
  description: Owning core instance.
- name: focus_text
  type: str
  description: Dereferenced or outer-door text scanned for glossary/prior matches.
- name: backend
  type: Any
  description: 48-layer KV backend used only if uncached glossary terms need KV projection.
- name: envelope
  type: Optional[Any]
  default: null
  kw_only: true
  description: Incoming RCGReferenceEnvelope validated before dereferencing.
- name: prior_rcg_summary
  type: str
  default: ''
  kw_only: true
  description: Existing prior notes block to merge idempotently.
- name: prior_latent_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Existing live KV handle IDs to preserve.
- name: exclude_node_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Node IDs excluded from self-matching during front-door scan.
- name: scope_node_id
  type: str
  default: '@rcg/global'
  kw_only: true
  description: Active G3 scope node URI.
- name: source_node_id
  type: str
  default: ''
  kw_only: true
  description: Provenance URI for newly ingested glossary definitions.
- name: strict_refs
  type: bool
  default: true
  kw_only: true
  description: Raise KeyError if any referenced @rcg/... URI is missing from TwoRCGBridge.
outputs:
  name: bundle
  type: CoreFrontDoorBundle
  description: Dereferenced records, canonical prior notes, live KV handle IDs, and 4D attention_gain_v1
    weights.
raises:
- type: ValueError
  description: Raised if envelope violates strict reference-only rules.
- type: KeyError
  description: Raised when strict_refs=True and an envelope references an unregistered @rcg/... node.
```

Target: `Research/pyramid_graph_model/module_arch/core.py::LosslessCore.attach_front_door_and_gains`.
