---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.core.LosslessCore.commit_and_emit_refs
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: commit_and_emit_refs
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_1_core/node_0_5_2_1_1_LosslessCore/node_0_5_2_1_1_1_commit_and_emit_refs/CORE_0_5_2_1_1_1_commit_and_emit_refs.md
super_node:
    name: LosslessCore
    path: ../CORE_0_5_2_1_1_LosslessCore.md
sub_nodes: []
---

# CORE 0_5_2_1_1_1 — commit_and_emit_refs

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.core.LosslessCore.commit_and_emit_refs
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

Enforces Write-Before-Send by persisting newly created/updated nodes, 48-layer KV handles, and typed `RCGConnector` edges into `[0_5_0]` first, then constructing and validating a strict reference-only `RCGReferenceEnvelope`.

## algorithm_and_behavior

1. **Bridge Presence Check:** Verify `self.bridge is not None` (raising `RuntimeError` if unbound).
2. **Persist Nodes & Live KV Handles (`TwoRCGBridge`):**
   - For each item in `node_writes` (tuple/dict of `node_id`, `payload_spec`, optional `kv_handle`, optional `certainty_meta`), register or update the node in `RCG 1` + `RCG 2` via `self.bridge` and collect its canonical `@rcg/...` URI into `emitted_refs`.
3. **Register Typed Connectors (`ActiveRCGCircuit`):**
   - When `self.circuit is not None` and `connector_edges` is non-empty, bind every `(src_ref, dst_ref, relation_type, weight)` edge via `RCGConnectorRegistry` / `ActiveRCGCircuit` (`sub_node_of`, `co_node_of`, `depends_on`, `specifies`, `data_for`, `conflicts_with`, `blames_sub_node`).
   - Optionally trigger `self.circuit.propagate_messages(...)` when `propagate=True` so downstream `received_context` reflects the newly committed graph mutations immediately.
4. **Build & Validate Outbound `RCGReferenceEnvelope`:**
   - Call `build_reference_envelope(sender_module=self.module_name, receiver_module=receiver_module, target_ref=target_ref, ref_ids=emitted_refs, relation=relation, control_ref=control_ref)`.
   - Run `assert_reference_only_envelope(env)` to guarantee zero raw prose, code, test, or traceback payloads escape.
   - Return the validated `RCGReferenceEnvelope`.

## rcg_and_kv_invariants

- **Atomic Write-Before-Send Ordering:** Every `@rcg/...` URI inside the returned envelope is guaranteed to exist in `self.bridge` before the envelope object is even constructed.
- **Strict URI Format:** Every emitted reference starts with `@rcg/` and matches `^@rcg/[A-Za-z0-9_./-]+$`.

## edge_cases_and_failure_modes

- **Empty `node_writes` with Existing `extra_refs`:** Supports forwarding strictly pre-existing `@rcg/...` references (e.g., `M2` liaison routing) while still verifying all refs exist in `self.bridge`.
- **Invalid Non-`@rcg/` URI in `target_ref` or `extra_refs`:** Rejected immediately by `assert_reference_only_envelope` with `ValueError`.

## design

```yaml
inputs:
- name: self
  type: LosslessCore
  description: Owning core instance with bound bridge.
- name: receiver_module
  type: str
  description: Destination module or liaison identifier.
- name: target_ref
  type: str
  description: Primary focal @rcg/... node URI for the receiver.
- name: relation
  type: str
  description: Typed handoff intent/relation (e.g., 'dispatch_build', 'verdict_ready', 'repair_cue').
- name: node_writes
  type: Sequence[Dict[str, Any]]
  default: ()
  kw_only: true
  description: Node specs and optional KV handles to persist into TwoRCGBridge before sending.
- name: connector_edges
  type: Sequence[Tuple[str, str, str, float]]
  default: ()
  kw_only: true
  description: Typed RCGConnector edges (src_ref, dst_ref, relation_type, weight) to bind.
- name: extra_refs
  type: Sequence[str]
  default: ()
  kw_only: true
  description: Additional existing @rcg/... URIs included in envelope.ref_ids.
- name: control_ref
  type: Optional[str]
  default: null
  kw_only: true
  description: Optional @rcg/ops/... scheduling/budget state reference.
- name: propagate
  type: bool
  default: false
  kw_only: true
  description: When True, run ActiveRCGCircuit.propagate_messages after binding edges.
outputs:
  name: envelope
  type: Any
  description: Validated reference-only RCGReferenceEnvelope containing strictly persisted @rcg/... URIs.
raises:
- type: RuntimeError
  description: Raised if self.bridge is None when committing writes.
- type: ValueError
  description: Raised if any emitted ref fails assert_reference_only_envelope.
```

Target: `Research/pyramid_graph_model/module_arch/core.py::LosslessCore.commit_and_emit_refs`.
