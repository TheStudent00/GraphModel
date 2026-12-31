---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus

1. All 5 level-5 method sub-nodes (`route_logistics_envelope`, `get_contacts`, `record_outer_door_event`, `export_messages`, `export_transcript`) pass their individual `CHECK_*.md` suites.
2. Initializes `envelopes`, `envelope_inboxes` (for every module in `CANONICAL_MODULES`), `routing_log`, `outer_door_events`, `_tick=0`, `contacts` (`DEFAULT_CONTACTS` default), and `gate` (`ChronologyInertGate` default with `current_tau() == 0.5`).
3. Preserves atomic state invariants across failed envelopes and invalid outer-door events.
