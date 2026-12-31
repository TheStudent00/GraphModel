---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.DereferencedEnvelopeBundle
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: DereferencedEnvelopeBundle
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_1_DereferencedEnvelopeBundle/CORE_0_5_1_1_1_DereferencedEnvelopeBundle.md
super_node:
    name: dereference_and_validation
    path: ../CORE_0_5_1_1_dereference_and_validation.md
sub_nodes: []
---

# CORE 0_5_1_1_1 — DereferencedEnvelopeBundle

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.DereferencedEnvelopeBundle
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [dereference_and_validation](../CORE_0_5_1_1_dereference_and_validation.md)

## sub_nodes

*(none yet)*

## definition

Immutable `@dataclass(frozen=True)` read-view returned by `dereference_envelope_bundle`, bundling an envelope's Hub-resolved `RCG 1` specs, live 48-layer `RCG 2` KV handles, `1`-hop typed connectors, propagated `ActiveRCGCircuit` context, and `4D` KV attention gains.

## exact_dataclass_schema

| Field | Python Type | Description |
|---|---|---|
| `envelope` | `RCGReferenceEnvelope` | The validated reference-only envelope that triggered this dereference |
| `target_record` | `Dict[str, Any]` | Resolved Hub record for `envelope.target_ref` (`rcg1_spec`, `kv_handle_id`, `certainty_u`, `rung`, `status`, `kind`) |
| `referenced_records` | `Dict[str, Dict[str, Any]]` | Mapping `{uri: resolved_record}` for every URI in `envelope.all_refs(include_control=False)` |
| `neighborhood_edges` | `Tuple[Dict[str, Any], ...]` | `1`-hop typed `RCGConnector` bindings (`sub_node_of`, `co_node_of`, `depends_on`, `specifies`, `data_for`, `conflicts_with`, `blames_sub_node`) incident to `envelope.target_ref` |
| `propagated_context` | `Dict[str, Any]` | Multi-hop `ActiveRCGCircuit.received_context` slice (`[0_5_0_2]`) collected for `envelope.target_ref` and referenced nodes |
| `attention_gains` | `Dict[str, float]` | Per-URI smooth `4D` KV `attention_gain_v1` log-gains computed by `[0_5_0_3]` (`rcg_input_certainty`) |
| `control_state` | `Optional[Dict[str, Any]]` | Resolved `@rcg/ops/*` state for `envelope.control_ref`; guaranteed `None` or ETA-scrubbed when `envelope.receiver_module == "code_builder"` |
| `dereference_latency_ms` | `float` | Wall-clock `O(1)` in-memory dereference duration in milliseconds |

## invariants

- Receivers consume `DereferencedEnvelopeBundle` locally inside their own module step and MUST NEVER forward a `DereferencedEnvelopeBundle` across a module boundary (only `RCGReferenceEnvelope` may cross boundaries).
- All returned `kv_handle_id` values remain model-native GPU handles in `TwoRCGBridge` (`[0_5_0_0]`) without re-encoding or copying tensors.

## design

```yaml
decorator: "dataclass(frozen=True)"
inputs:
  - name: envelope
    type: RCGReferenceEnvelope
    description: "Validated source envelope."
  - name: target_record
    type: Dict[str, Any]
    description: "Resolved Hub record for target_ref including RCG 1 spec and RCG 2 KV handle."
  - name: referenced_records
    type: Dict[str, Dict[str, Any]]
    description: "Resolved Hub records keyed by @rcg/... URI."
  - name: neighborhood_edges
    type: Tuple[Dict[str, Any], ...]
    description: "1-hop typed RCGConnector bindings incident to target_ref."
  - name: propagated_context
    type: Dict[str, Any]
    description: "Multi-hop ActiveRCGCircuit.received_context slice for target_ref and refs."
  - name: attention_gains
    type: Dict[str, float]
    description: "Per-URI 7-signal certainty 4D KV attention_gain_v1 weights."
  - name: control_state
    type: Optional[Dict[str, Any]]
    default: "None"
    description: "Resolved @rcg/ops/* control node state (ETA-scrubbed for code_builder)."
  - name: dereference_latency_ms
    type: float
    default: "0.0"
    description: "In-memory resolution wall-clock duration in milliseconds."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.dereference_envelope_bundle
    name: dereference_envelope_bundle
    contract: "Sole factory constructing DereferencedEnvelopeBundle from an RCGReferenceEnvelope and TwoRCGBridge."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`DereferencedEnvelopeBundle`).
