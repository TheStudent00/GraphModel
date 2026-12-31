---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.to_audit_dict
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: to_audit_dict
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_1_RCGReferenceEnvelope/node_0_5_1_0_1_1_to_audit_dict/CORE_0_5_1_0_1_1_to_audit_dict.md
super_node:
    name: RCGReferenceEnvelope
    path: ../CORE_0_5_1_0_1_RCGReferenceEnvelope.md
sub_nodes: []
---

# CORE 0_5_1_0_1_1 — to_audit_dict

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.to_audit_dict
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

Serializes an `RCGReferenceEnvelope` into a deterministic, JSON-serializable, 13-key reference-only dictionary for `stage_messages.json` archival and offline auditing.

## algorithm_steps

1. Emit an explicit 13-key dictionary (never relying on unguarded `asdict` extensions that could silently serialize accidental extra state):
   - `"envelope_id": self.envelope_id`
   - `"sender_module": self.sender_module`
   - `"sender_ref": self.sender_ref`
   - `"receiver_module": self.receiver_module`
   - `"receiver_ref": self.receiver_ref`
   - `"target_ref": self.target_ref`
   - `"ref_ids": list(self.ref_ids)`
   - `"relation": self.relation`
   - `"intent": self.intent`
   - `"control_ref": self.control_ref`
   - `"liaison": self.liaison`
   - `"tick": int(self.tick)`
   - `"timestamp": float(self.timestamp)`
2. Return the dictionary; `json.dumps(env.to_audit_dict(), sort_keys=True)` produces deterministic canonical JSON.

## edge_cases_and_invariants

- Output keys MUST equal `ENVELOPE_ALLOWED_KEYS` (exact 13 keys, zero `payload`, `plain_summary`, or raw-text keys).
- Round-trips losslessly with `RCGReferenceEnvelope.from_audit_dict(env.to_audit_dict()) == env`.

## design

```yaml
inputs:
  - name: self
    type: RCGReferenceEnvelope
    description: "Validated immutable reference envelope."
outputs:
  name: serialized_envelope
  type: Dict[str, Any]
  description: "Exact 13-key JSON-serializable mapping with ref_ids encoded as List[str]."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.RCGReferenceEnvelope.from_audit_dict
    name: from_audit_dict
    contract: "Exact inverse deserializer verifying schema closure."
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (`RCGReferenceEnvelope.to_audit_dict`).
