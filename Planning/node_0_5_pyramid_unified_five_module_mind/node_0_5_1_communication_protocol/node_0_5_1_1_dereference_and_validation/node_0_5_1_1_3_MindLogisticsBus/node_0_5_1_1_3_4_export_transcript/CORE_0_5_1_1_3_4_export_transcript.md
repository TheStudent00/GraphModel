---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.export_transcript
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: export_transcript
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_3_MindLogisticsBus/node_0_5_1_1_3_4_export_transcript/CORE_0_5_1_1_3_4_export_transcript.md
super_node:
    name: MindLogisticsBus
    path: ../CORE_0_5_1_1_3_MindLogisticsBus.md
sub_nodes: []
---

# CORE 0_5_1_1_3_4 — export_transcript

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.export_transcript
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

Renders and optionally writes the reference-only `stage_messages_transcript.md` listing solely ticks, canonical module endpoints, relation/intent tokens, routing path, `@rcg/...` URIs, and audited outer-door events.

## algorithm_steps

1. Initialize `lines = ["# RCG Reference-Only Stage Transcript", ""]`.
2. For each `entry` in `self.routing_log`, extract `env = entry["envelope"]`, `routed_via = entry["routed_via"]`, `refs = ", ".join([env["target_ref"], *env["ref_ids"]])`, optional `control={env['control_ref']}`, and append `- tick=... | <sender> -> <receiver> | relation=... | intent=... | routed_via=... | refs=[...]`.
3. If `self.outer_door_events` is non-empty, append `## Outer Door Events` and one bullet per event (`tick`, `door`, `target_ref`).
4. Join lines with `"\n"` + trailing newline (`rendered`), optionally write UTF-8 text to `md_path` (creating enclosing directories), and return `rendered`.

## design

```yaml
inputs:
  - name: self
    type: MindLogisticsBus
    description: "Logistics bus instance."
  - name: md_path
    type: Optional[Union[Path, str]]
    default: "None"
    description: "Optional filesystem path for stage_messages_transcript.md."
outputs:
  name: rendered_transcript
  type: str
  description: "Markdown transcript containing strictly reference-only routing lines."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.audit_envelope_transcript
    name: audit_envelope_transcript
    contract: "Scans exported markdown transcripts for raw-code or held-out leaks."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`MindLogisticsBus.export_transcript`).
