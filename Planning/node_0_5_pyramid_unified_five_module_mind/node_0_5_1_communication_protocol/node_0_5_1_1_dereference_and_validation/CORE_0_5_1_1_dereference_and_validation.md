---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: dereference_and_validation
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/CORE_0_5_1_1_dereference_and_validation.md
super_node:
    name: communication_protocol
    path: ../CORE_0_5_1_communication_protocol.md
sub_nodes:
    - name: assert_reference_only_envelope
      path: node_0_5_1_1_0_assert_reference_only_envelope/CORE_0_5_1_1_0_assert_reference_only_envelope.md
    - name: DereferencedEnvelopeBundle
      path: node_0_5_1_1_1_DereferencedEnvelopeBundle/CORE_0_5_1_1_1_DereferencedEnvelopeBundle.md
    - name: dereference_envelope_bundle
      path: node_0_5_1_1_2_dereference_envelope_bundle/CORE_0_5_1_1_2_dereference_envelope_bundle.md
    - name: MindLogisticsBus
      path: node_0_5_1_1_3_MindLogisticsBus/CORE_0_5_1_1_3_MindLogisticsBus.md
    - name: audit_envelope_transcript
      path: node_0_5_1_1_4_audit_envelope_transcript/CORE_0_5_1_1_4_audit_envelope_transcript.md
    - name: ChronologyInertGate
      path: node_0_5_1_1_5_ChronologyInertGate/CORE_0_5_1_1_5_ChronologyInertGate.md
---

# CORE 0_5_1_1 — dereference_and_validation

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [communication_protocol](../CORE_0_5_1_communication_protocol.md)

## sub_nodes

- [assert_reference_only_envelope](node_0_5_1_1_0_assert_reference_only_envelope/CORE_0_5_1_1_0_assert_reference_only_envelope.md) — Zero-LLM deterministic runtime and test guard validating that an inter-module handoff is a strict `RCGReferenceEnvelope` containing only canonical, Hub-registered `@rcg/...` URIs with zero raw payload leaks and zero `M3` ETA firewall breaches.
- [DereferencedEnvelopeBundle](node_0_5_1_1_1_DereferencedEnvelopeBundle/CORE_0_5_1_1_1_DereferencedEnvelopeBundle.md) — Immutable `@dataclass(frozen=True)` read-view returned by `dereference_envelope_bundle`, bundling an envelope's Hub-resolved `RCG 1` specs, live 48-layer `RCG 2` KV handles, `1`-hop typed connectors, propagated `ActiveRCGCircuit` context, and `4D` KV attention gains.
- [dereference_envelope_bundle](node_0_5_1_1_2_dereference_envelope_bundle/CORE_0_5_1_1_2_dereference_envelope_bundle.md) — `O(1)` in-memory Dereference-on-Read gateway that validates an incoming `RCGReferenceEnvelope`, resolves all referenced `@rcg/...` URIs through `TwoRCGBridge.dereference_rcg_refs`, and pulls live 48-layer KV handles, `1`-hop connectors, propagated `received_context`, and `4D` KV attention gains.
- [MindLogisticsBus](node_0_5_1_1_3_MindLogisticsBus/CORE_0_5_1_1_3_MindLogisticsBus.md) — Strict reference-only inter-module routing bus with atomic failure guarantees, `DEFAULT_CONTACTS` direct-contact topology, `ChronologyInertGate` urgency threshold gating (`current_tau()` vs `fused_urgency`), and auditable `stage_messages.json` / `stage_messages_transcript.md` export.
- [audit_envelope_transcript](node_0_5_1_1_4_audit_envelope_transcript/CORE_0_5_1_1_4_audit_envelope_transcript.md) — Deterministic zero-LLM auditor scanning `stage_messages.json` and `stage_messages_transcript.md` to certify `100%` `RCGReferenceEnvelope` conformance, zero raw-payload leaks, zero `M3` ETA leaks, zero held-out grading leaks, and strict two-outer-door boundary compliance.
- [ChronologyInertGate](node_0_5_1_1_5_ChronologyInertGate/CORE_0_5_1_1_5_ChronologyInertGate.md) — Inert Horizon-3 urgency threshold gate (`tau=0.5`, `delta=0.0` until chronology activates / `min_chronology_runs` is met) used by `MindLogisticsBus` to gate direct-contact hops vs.

## definition

Zero-LLM envelope validator, `O(1)` Dereference-on-Read gateway, strict logistics router, and stage transcript auditor (`Research/pyramid_graph_model/protocol/dereference_and_validation.py`; compat `mind_logistics.py`).

## validation_and_dereference_contract

1. **Deterministic Rejection (`assert_reference_only_envelope`):** Fails loudly at runtime and in unit tests with `ReferenceOnlyViolationError` if any envelope embeds raw specification prose, source code strings, test strings, failure tracebacks, or ad-hoc payload dicts instead of registered `@rcg/...` references, or breaches the `M3` ETA reference firewall.
2. **`O(1)` Dereference-on-Read Pairing (`dereference_envelope_bundle` -> `DereferencedEnvelopeBundle`):** Receivers pass validated envelopes straight into `dereference_envelope_bundle(envelope, bridge)`, which delegates URI lookup to `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) to resolve live 48-layer `RCG 2` KV handles, `1`-hop typed `RCGConnector` bindings (`[0_5_0_1]`), propagated `circuit.received_context` (`[0_5_0_2]`), and `[0_5_0_3]` 7-signal certainty `4D` KV `attention_gain_v1` weights in `O(1)` in memory with zero GPU overhead.
3. **Auditable Reference-Only Routing & Stage Transcript (`MindLogisticsBus`, `ChronologyInertGate`, `audit_envelope_transcript`):** Records every inter-module and `M2` liaison handoff in `stage_messages.json` (`protocol_version="rcg_reference_only_v1"`) and `stage_messages_transcript.md` with zero raw-payload leaks and zero held-out grading leaks.
4. **Non-Circular Import Strategy:** `dereference_and_validation.py` imports symbols and constants from `reference_envelope.py` (`[0_5_1_0]`) at module top level; `reference_envelope.py` keeps zero top-level runtime imports from `dereference_and_validation.py` (using a lazy function-local import `from .dereference_and_validation import assert_reference_only_envelope` inside `build_reference_envelope` and `RCGReferenceEnvelope.from_audit_dict`), eliminating circular import cycles.

## co_node_boundaries

- **Upstream Premises:** `RCGReferenceEnvelope` packets and `ReferenceOnlyViolationError` from `reference_envelope` (`[0_5_1_0]`); `O(1)` resolver from `node` (`[0_5_0_0]`).
- **Co-Nodes:** Invoked by `core` (`[0_5_2_1]`), `M2` liaisons (`[0_5_4_1]`), `M5` (`[0_5_4_4]`), and `orchestrator` (`[0_5_4_5]`).
- **Downstream Dependents:** Guarantees every module inside `[0_5_4]` (`five_module_mind`) communicates exclusively by `@rcg/...` reference.

## design

```yaml
sub_nodes:
  - assert_reference_only_envelope
  - DereferencedEnvelopeBundle
  - dereference_envelope_bundle
  - MindLogisticsBus
  - audit_envelope_transcript
  - ChronologyInertGate
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (compat: `Research/pyramid_graph_model/mind_logistics.py`).
