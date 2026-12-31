---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core.ContextCore.activate_rcg_context
level: 6
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: activate_rcg_context
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_1_context_core/node_0_5_2_2_1_0_ContextCore/node_0_5_2_2_1_0_1_activate_rcg_context/CORE_0_5_2_2_1_0_1_activate_rcg_context.md
super_node:
    name: ContextCore
    path: ../CORE_0_5_2_2_1_0_ContextCore.md
sub_nodes: []
---

# CORE 0_5_2_2_1_0_1 — activate_rcg_context

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core.ContextCore.activate_rcg_context
- **level:** 6
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ContextCore](../CORE_0_5_2_2_1_0_ContextCore.md)

## sub_nodes

*(none — leaf node)*

## definition

Wakes `ContextCore` on demand to dereference focal `@rcg/...` neighborhoods and `circuit.received_context`, apply 7-axis certainty `4D` `attention_gain_v1` weights, and produce context KV handles via its `local_depth=0` `2D` pyramid.

## algorithm_and_behavior

1. **Dormancy Check:** Call `should_activate(...)`. If `False`, set `self.is_dormant = True`, `self.last_activated_refs = []`, and return `{"dormant": True, "pyramid_result": None, "latent_ids": [], "attention_gains": {}, "prior_notes_block": ""}` with `0` GPU calls.
2. **Collect Focal RCG Neighborhood & `received_context`:**
   - Start with explicit `context_refs` from the validated `RCGReferenceEnvelope`.
   - When `self.circuit is not None` and `target_ref`: pull `1`-hop `co-node` / `depends_on` / `specifies` / `data_for` / `conflicts_with` / `blames_sub_node` neighbor refs AND propagated `self.circuit.received_context.get(target_ref, [])`.
3. **Dereference & Score 7-Axis Certainty:**
   - Call `self.attach_front_door_and_gains(...)` over the dereferenced context text and collected `@rcg/...` refs to compute `CoreFrontDoorBundle` (`resolved_refs`, `prior_notes_block`, `latent_ids`, `attention_gains`).
   - Annotate slot directives via `annotate_slot_certainty_directive` (`[0_5_0_3]`) so `Rung 0` empirical witnesses and in-scope `G3` glossary definitions carry top gain while stale or disputed priors carry explicit caution labels and damped gain.
4. **Digest Context KV Handles:**
   - Assemble the certainty-ordered context text block (or explicit `context_text` augmented with `received_context` entries) and run `self.pyramid.forward(..., backend, prior_rcg_summary=bundle.prior_notes_block, prior_latent_ids=bundle.latent_ids)` (`local_depth=0`, `2d`).
   - Set `self.is_dormant = False`, record `self.last_activated_refs`, and return `{"dormant": False, "pyramid_result": ctx_res, "latent_ids": bundle.latent_ids, "attention_gains": bundle.attention_gains, "prior_notes_block": bundle.prior_notes_block, "received_context_count": len(rcvd)}`.

## rcg_and_kv_invariants

- **Certainty Monotonicity:** Within a single activation call, `Rung 0` empirical nodes and exact-scope glossary definitions always receive strictly higher `attention_gain_v1` than disputed or out-of-scope priors.
- **No Unchecked Raw Payloads:** Every neighbor and `received_context` item resolves strictly by `@rcg/...` reference via `TwoRCGBridge`.

## edge_cases_and_failure_modes

- **Dormant Bypass:** Returns cleanly with `pyramid_result=None` and `0` backend calls.
- **High Fan-In Neighborhood (`> 16` neighbors):** Ranks neighbors by `attention_gain_v1` descending and caps active context slots cleanly to preserve `48-layer` KV memory budget without dropping `Rung 0` witnesses or active conflicts.

## design

```yaml
inputs:
- name: self
  type: ContextCore
  description: Owning ContextCore instance.
- name: backend
  type: Any
  description: 48-layer KV backend.
- name: target_ref
  type: str
  default: ''
  kw_only: true
  description: Focal @rcg/... node URI.
- name: context_text
  type: str
  default: ''
  kw_only: true
  description: Optional explicit context text.
- name: envelope
  type: Optional[Any]
  default: null
  kw_only: true
  description: Incoming validated RCGReferenceEnvelope.
- name: prior_rcg_summary
  type: str
  default: ''
  kw_only: true
  description: Pre-merged canonical E4b prior notes.
- name: prior_latent_ids
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Pre-merged live KV handle IDs.
- name: context_refs
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Explicit @rcg/... context references.
- name: scope_node_id
  type: str
  default: '@rcg/global'
  kw_only: true
  description: G3 scope URI for glossary isolation.
- name: force_activate
  type: bool
  default: false
  kw_only: true
  description: Force activation bypassing dormancy gate.
outputs:
  name: activation_result
  type: Dict[str, Any]
  description: Dict containing dormant flag, optional LosslessPyramidResult, live latent_ids, attention_gains,
    and prior_notes_block.
co_nodes:
- name: should_activate
  contract: Determines whether ContextCore wakes or bypasses with 0 GPU calls.
```

Target: `Research/pyramid_graph_model/module_arch/trinity/context_core.py::ContextCore.activate_rcg_context`.
