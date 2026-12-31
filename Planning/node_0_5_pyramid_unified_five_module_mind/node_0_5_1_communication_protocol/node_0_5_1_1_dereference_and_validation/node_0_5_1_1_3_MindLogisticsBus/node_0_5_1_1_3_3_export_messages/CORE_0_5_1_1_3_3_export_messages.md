---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.export_messages
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: export_messages
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_3_MindLogisticsBus/node_0_5_1_1_3_3_export_messages/CORE_0_5_1_1_3_3_export_messages.md
super_node:
    name: MindLogisticsBus
    path: ../CORE_0_5_1_1_3_MindLogisticsBus.md
sub_nodes: []
---

# CORE 0_5_1_1_3_3 — export_messages

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.export_messages
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [MindLogisticsBus](../CORE_0_5_1_1_3_MindLogisticsBus.md)

## sub_nodes

*(none yet)*

## definition

Returns and optionally writes the deterministic `rcg_reference_only_v1` `stage_messages.json` payload containing strictly reference-only envelope audit dicts and audited outer-door events.

## algorithm_steps

1. Assemble `payload = {"protocol_version": "rcg_reference_only_v1", "total_envelopes": len(self.envelopes), "envelopes": list(self.routing_log), "outer_door_events": list(self.outer_door_events)}`.
2. If `json_path is not None`: convert to `Path(json_path)`, create enclosing directories (`mkdir(parents=True, exist_ok=True)`), and write `json.dumps(payload, indent=2, sort_keys=True)` in UTF-8.
3. Return `payload`.

## design

```yaml
inputs:
  - name: self
    type: MindLogisticsBus
    description: "Logistics bus instance."
  - name: json_path
    type: Optional[Union[Path, str]]
    default: "None"
    description: "Optional filesystem path for stage_messages.json."
outputs:
  name: stage_messages_payload
  type: Dict[str, Any]
  description: "rcg_reference_only_v1 JSON payload dictionary."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.audit_envelope_transcript
    name: audit_envelope_transcript
    contract: "Audits the exported stage_messages.json payload for strict reference-only conformance."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`MindLogisticsBus.export_messages`).
