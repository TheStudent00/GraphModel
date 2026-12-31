---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.record_outer_door_event.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.record_outer_door_event

1. Accepts `"m1_entry"` and `"m5_exit"` with canonical `@rcg/...` URIs and appends `{"door", "target_ref", "tick"}` to `self.outer_door_events`.
2. Rejects unauthorized door labels (e.g. `"m3_shortcut"`) with `ReferenceOnlyViolationError(violation_code='OUTER_DOOR_MISUSE')` without mutating `self.outer_door_events`.
