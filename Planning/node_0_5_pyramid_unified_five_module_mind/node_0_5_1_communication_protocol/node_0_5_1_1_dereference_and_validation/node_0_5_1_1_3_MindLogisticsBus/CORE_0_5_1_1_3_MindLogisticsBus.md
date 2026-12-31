---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: MindLogisticsBus
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_3_MindLogisticsBus/CORE_0_5_1_1_3_MindLogisticsBus.md
super_node:
    name: dereference_and_validation
    path: ../CORE_0_5_1_1_dereference_and_validation.md
sub_nodes:
    - name: route_logistics_envelope
      path: node_0_5_1_1_3_0_route_logistics_envelope/CORE_0_5_1_1_3_0_route_logistics_envelope.md
    - name: get_contacts
      path: node_0_5_1_1_3_1_get_contacts/CORE_0_5_1_1_3_1_get_contacts.md
    - name: record_outer_door_event
      path: node_0_5_1_1_3_2_record_outer_door_event/CORE_0_5_1_1_3_2_record_outer_door_event.md
    - name: export_messages
      path: node_0_5_1_1_3_3_export_messages/CORE_0_5_1_1_3_3_export_messages.md
    - name: export_transcript
      path: node_0_5_1_1_3_4_export_transcript/CORE_0_5_1_1_3_4_export_transcript.md
---

# CORE 0_5_1_1_3 — MindLogisticsBus

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [dereference_and_validation](../CORE_0_5_1_1_dereference_and_validation.md)

## sub_nodes

- [route_logistics_envelope](node_0_5_1_1_3_0_route_logistics_envelope/CORE_0_5_1_1_3_0_route_logistics_envelope.md) — `MindLogisticsBus` method validating and routing strict `RCGReferenceEnvelope` handoffs between `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` and `M2`'s three `local_depth=0` liaisons, logging every hop to the auditable reference-only stage transcript.
- [get_contacts](node_0_5_1_1_3_1_get_contacts/CORE_0_5_1_1_3_1_get_contacts.md) — Returns the authorized direct-contact receiver `FrozenSet[str]` for a given module identifier or alias from `self.contacts`.
- [record_outer_door_event](node_0_5_1_1_3_2_record_outer_door_event/CORE_0_5_1_1_3_2_record_outer_door_event.md) — Records an audited `m1_entry` or `m5_exit` outer-door boundary marker into `self.outer_door_events` and returns a copy of the event dictionary.
- [export_messages](node_0_5_1_1_3_3_export_messages/CORE_0_5_1_1_3_3_export_messages.md) — Returns and optionally writes the deterministic `rcg_reference_only_v1` `stage_messages.json` payload containing strictly reference-only envelope audit dicts and audited outer-door events.
- [export_transcript](node_0_5_1_1_3_4_export_transcript/CORE_0_5_1_1_3_4_export_transcript.md) — Renders and optionally writes the reference-only `stage_messages_transcript.md` listing solely ticks, canonical module endpoints, relation/intent tokens, routing path, `@rcg/...` URIs, and audited outer-door events.

## definition

Strict reference-only inter-module routing bus with atomic failure guarantees, `DEFAULT_CONTACTS` direct-contact topology, `ChronologyInertGate` urgency threshold gating (`current_tau()` vs `fused_urgency`), and auditable `stage_messages.json` / `stage_messages_transcript.md` export.

## default_contacts_and_state

`DEFAULT_CONTACTS: Dict[str, FrozenSet[str]]`:

| Sender Canonical Module | Authorized Direct Contacts (`FrozenSet[str]`) |
|---|---|
| `input_analysis` | `{"operations_coordinating"}` |
| `operations_coordinating` | `{"input_analysis", "code_builder", "laboratory", "final_delivery", "mindseye"}` |
| `code_builder` | `{"operations_coordinating", "laboratory"}` |
| `laboratory` | `{"operations_coordinating", "code_builder"}` |
| `final_delivery` | `{"operations_coordinating", "mindseye"}` |
| `mindseye` | `{"operations_coordinating"}` |

Instance attributes initialized in `__init__(self, *, contacts: Optional[Dict[str, FrozenSet[str]]] = None, gate: Optional[ChronologyInertGate] = None) -> None`:

- `envelopes: List[RCGReferenceEnvelope]` — monotonically appended validated envelopes.
- `envelope_inboxes: Dict[str, List[RCGReferenceEnvelope]]` — per-canonical-module inbox keyed by all entries in `CANONICAL_MODULES`.
- `routing_log: List[Dict[str, Any]]` — ordered list of `{"envelope": routed_env.to_audit_dict(), "routed_via": routed_via}` entries.
- `outer_door_events: List[Dict[str, Any]]` — ordered `m1_entry` / `m5_exit` audit events.
- `_tick: int` — monotonic logistics bus tick initialized to `0`.
- `contacts: Dict[str, FrozenSet[str]]` — shallow copy of `contacts` or `DEFAULT_CONTACTS`.
- `gate: ChronologyInertGate` — supplied gate or fresh `ChronologyInertGate()` (`tau=0.5`, `delta=0.0`).

## chronology_gate_integration

- During `route_logistics_envelope`, reads `current_tau = float(self.gate.current_tau())` and computes `fused_urgency = float(urgency_llm)` in Phase B, bridging directly to the Horizon-3 urgency threshold gate while keeping `delta=0.0` inert until chronology activates.
- Authorized direct contacts require `force_direct or fused_urgency >= current_tau`; otherwise hops fall back cleanly to `operations_coordinating` (`M2`) via an `@rcg/ops/reroute/tick_<n>` node.

## design

```yaml
inputs:
  - name: contacts
    type: Optional[Dict[str, FrozenSet[str]]]
    default: "None"
    kw_only: true
    description: "Optional override for DEFAULT_CONTACTS direct-routing table."
  - name: gate
    type: Optional[ChronologyInertGate]
    default: "None"
    kw_only: true
    description: "Optional ChronologyInertGate providing current_tau() urgency threshold."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.ChronologyInertGate
    name: ChronologyInertGate
    contract: "Supplies current_tau() threshold compared against fused_urgency = float(urgency_llm)."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Enforced pre-route and post-route before mutating bus state."
sub_nodes:
  - route_logistics_envelope
  - get_contacts
  - record_outer_door_event
  - export_messages
  - export_transcript
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`MindLogisticsBus`, `DEFAULT_CONTACTS`; compat `mind_logistics.py`).
