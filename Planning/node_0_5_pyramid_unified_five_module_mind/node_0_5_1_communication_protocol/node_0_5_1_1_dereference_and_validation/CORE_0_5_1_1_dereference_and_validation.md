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
      designation: code (function)
      has_core: false
    - name: route_logistics_envelope
      designation: code (method)
      has_core: false
    - name: audit_envelope_transcript
      designation: code (function)
      has_core: false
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

- assert_reference_only_envelope — code (function) *(has_core: false)*
- route_logistics_envelope — code (method) *(has_core: false)*
- audit_envelope_transcript — code (function) *(has_core: false)*

## definition

Zero-LLM envelope validator, logistics router, and transcript auditor (`Research/pyramid_graph_model/protocol/dereference_and_validation.py`; compat `mind_logistics.py`). Pairs with `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) for `O(1)` Dereference-on-Read while running `assert_reference_only_envelope` at every `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` boundary so zero raw side-channel payloads leak between modules.

## validation_and_dereference_contract

1. **Deterministic Rejection (`assert_reference_only_envelope`):** Fails loudly at runtime and in unit tests if any envelope embeds raw specification prose, source code strings, test strings, failure tracebacks, or ad-hoc payload dicts instead of registered `@rcg/...` references.
2. **`O(1)` Dereference-on-Read Pairing:** Receivers pass envelope `target_ref` and `ref_ids` straight into `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`), resolving live 48-layer `RCG 2` KV handles, `co-node`/`sub_node` neighborhoods, `[0_5_0_3]` `attention_gain_v1` weights, and `[0_5_0_2]` propagated `circuit.received_context` in `O(1)` in memory with zero GPU overhead.
3. **Auditable Stage Transcript (`stage_messages.json` / `stage_messages_transcript.md`):** `route_logistics_envelope` and `audit_envelope_transcript` record every inter-module and `M2` liaison handoff with zero held-out grading leaks.

## co_node_boundaries

- **Upstream Premises:** `RCGReferenceEnvelope` packets from `reference_envelope` (`[0_5_1_0]`); `O(1)` resolver from `node` (`[0_5_0_0]`).
- **Co-Nodes:** Invoked by `LosslessCore` (`[0_5_2_1]`), `M2` liaisons (`[0_5_4_1]`), and `orchestrator` (`[0_5_4_5]`).
- **Downstream Dependents:** Guarantees every module inside `[0_5_4]` (`five_module_mind`) communicates exclusively by `@rcg/...` reference.

## design

```yaml
inline:
  assert_reference_only_envelope:
    designation: code (function)
    description: "Validates that an envelope contains strictly @rcg/... references and fails loudly on any raw prose, code, test, traceback, or side-channel dict."
  route_logistics_envelope:
    designation: code (method)
    description: "Routes validated RCGReferenceEnvelope handoffs between modules/liaisons and logs each hop to the auditable stage transcript."
  audit_envelope_transcript:
    designation: code (function)
    description: "Audits stage_messages.json and stage_messages_transcript.md to verify zero raw-payload leaks and zero held-out test leakage."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (compat: `Research/pyramid_graph_model/mind_logistics.py`).
