---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.record_outer_door_event
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: record_outer_door_event
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_3_MindLogisticsBus/node_0_5_1_1_3_2_record_outer_door_event/CORE_0_5_1_1_3_2_record_outer_door_event.md
super_node:
    name: MindLogisticsBus
    path: ../CORE_0_5_1_1_3_MindLogisticsBus.md
sub_nodes: []
---

# CORE 0_5_1_1_3_2 — record_outer_door_event

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.record_outer_door_event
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

Records an audited `m1_entry` or `m5_exit` outer-door boundary marker into `self.outer_door_events` and returns a copy of the event dictionary.

## algorithm_steps

1. Verify `door in ("m1_entry", "m5_exit")`; otherwise raise `ReferenceOnlyViolationError(f"Unauthorized outer door: {door!r}", violation_code="OUTER_DOOR_MISUSE", offending_field="door", offending_value_preview=repr(door))`.
2. Canonicalize `target_ref` via `normalize_rcg_uri(target_ref, field_name="target_ref")`.
3. Resolve `event_tick = self._tick if tick is None else int(tick)`.
4. Build `event = {"door": door, "target_ref": norm_target, "tick": event_tick}`, append to `self.outer_door_events`, and return `dict(event)`.

## design

```yaml
inputs:
  - name: self
    type: MindLogisticsBus
    description: "Logistics bus instance."
  - name: door
    type: str
    description: "Audited outer-door label ('m1_entry' or 'm5_exit')."
  - name: target_ref
    type: str
    description: "Canonical @rcg/... URI anchored at the outer door."
  - name: tick
    type: Optional[int]
    default: "None"
    kw_only: true
    description: "Optional explicit tick; defaults to self._tick."
outputs:
  name: event_record
  type: Dict[str, Any]
  description: "Copy of recorded {'door', 'target_ref', 'tick'} boundary marker."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised with OUTER_DOOR_MISUSE on unauthorized door labels or URI violations on malformed target_ref."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.audit_envelope_transcript
    name: audit_envelope_transcript
    contract: "Verifies every recorded outer_door_events entry during transcript audits."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`MindLogisticsBus.record_outer_door_event`).
