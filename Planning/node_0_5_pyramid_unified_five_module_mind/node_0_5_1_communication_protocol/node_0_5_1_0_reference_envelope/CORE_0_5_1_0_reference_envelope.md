---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: reference_envelope
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/CORE_0_5_1_0_reference_envelope.md
super_node:
    name: communication_protocol
    path: ../CORE_0_5_1_communication_protocol.md
sub_nodes:
    - name: ReferenceOnlyViolationError
      path: node_0_5_1_0_0_ReferenceOnlyViolationError/CORE_0_5_1_0_0_ReferenceOnlyViolationError.md
    - name: RCGReferenceEnvelope
      path: node_0_5_1_0_1_RCGReferenceEnvelope/CORE_0_5_1_0_1_RCGReferenceEnvelope.md
    - name: normalize_rcg_uri
      path: node_0_5_1_0_2_normalize_rcg_uri/CORE_0_5_1_0_2_normalize_rcg_uri.md
    - name: build_reference_envelope
      path: node_0_5_1_0_3_build_reference_envelope/CORE_0_5_1_0_3_build_reference_envelope.md
---

# CORE 0_5_1_0 — reference_envelope

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [communication_protocol](../CORE_0_5_1_communication_protocol.md)

## sub_nodes

- [ReferenceOnlyViolationError](node_0_5_1_0_0_ReferenceOnlyViolationError/CORE_0_5_1_0_0_ReferenceOnlyViolationError.md) — Deterministic exception (`ValueError` subclass) raised whenever envelope construction, validation, routing, dereferencing, or transcript auditing detects a non-reference payload leak, malformed `@rcg/...` URI, unregistered Hub node, or `M3` ETA firewall breach.
- [RCGReferenceEnvelope](node_0_5_1_0_1_RCGReferenceEnvelope/CORE_0_5_1_0_1_RCGReferenceEnvelope.md) — Immutable `@dataclass(frozen=True)` reference-only inter-module handoff packet carrying strictly `@rcg/...` node identifiers and closed routing/intent tokens with zero raw payload fields.
- [normalize_rcg_uri](node_0_5_1_0_2_normalize_rcg_uri/CORE_0_5_1_0_2_normalize_rcg_uri.md) — Validates and canonicalizes a single `@rcg/...` Reflective Call Graph node URI against strict identifier grammar, rejecting raw prose, code snippets, path traversal, and malformed strings.
- [build_reference_envelope](node_0_5_1_0_3_build_reference_envelope/CORE_0_5_1_0_3_build_reference_envelope.md) — Canonical Write-Before-Send factory that normalizes module endpoints, validates closed relation/intent/liaison tokens, enforces the `M3` ETA reference firewall, optionally verifies Hub registration in `TwoRCGBridge`, and returns a validated frozen `RCGReferenceEnvelope`.

## definition

Strict reference-only `RCGReferenceEnvelope` schema, closed violation exception, URI normalizer, and Write-Before-Send constructor (`Research/pyramid_graph_model/protocol/reference_envelope.py`; compat `mind_logistics.py`).

## write_before_send_and_outer_doors

1. **Uniform 13-Field `RCGReferenceEnvelope`:** Carries strictly `@rcg/...` node identifiers (`sender_ref`, `receiver_ref`, `target_ref`, `ref_ids`, optional `control_ref`) plus closed routing/control identifiers (`envelope_id`, `sender_module`, `receiver_module`, `relation`, `intent`, `liaison`, `tick`, `timestamp`) — zero raw prose, code strings, test cases, failure tracebacks, or ad-hoc side-channel dicts.
2. **Write-Before-Send Rule:** A module cannot communicate any specification rule, glossary term, isolated `@rcg/input_analysis/data/*` artifact, `M2` `@rcg/ops/*` state, planned component, draft code, test suite, `CONFLICT_FLAGGED_M3B_VS_M3C` dispute, or `M4` empirical verdict/traceback unless it first writes that artifact as a proper `Reflective Call Graph` node + typed `RCGConnector` edge + certainty score + live 48-layer KV handle in `[0_5_0]`.
3. **Only Two Outer-Door Exceptions:** Raw payload crossing is permitted solely at (a) `M1` entry (`[0_5_4_0]`, `outer_door="m1_entry"`) where external task input enters and is immediately ingested into Active RCG nodes before any internal envelope is emitted, and (b) `M5` exit (`[0_5_4_4]`, `outer_door="m5_exit"`) where settled RCG artifacts compile deterministically to disk or post-hoc Cloud Tower verification.

## co_node_boundaries

- **Upstream Premises:** Registered `@rcg/...` node IDs and `@rcg/ops/*` control nodes written into `[0_5_0]` (`reflective_call_graph`).
- **Co-Nodes:** Validated, dereferenced, routed, and transcript-audited by `dereference_and_validation` (`[0_5_1_1]`).
- **Downstream Dependents:** Used as the exclusive internal handoff format across `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` (`[0_5_4]`).

## design

```yaml
sub_nodes:
  - ReferenceOnlyViolationError
  - RCGReferenceEnvelope
  - normalize_rcg_uri
  - build_reference_envelope
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (compat: `Research/pyramid_graph_model/mind_logistics.py`).
