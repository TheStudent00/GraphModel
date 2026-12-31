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
    - name: RCGReferenceEnvelope
      designation: code (class)
      has_core: false
    - name: build_reference_envelope
      designation: code (function)
      has_core: false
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

- RCGReferenceEnvelope — code (class) *(has_core: false)*
- build_reference_envelope — code (function) *(has_core: false)*

## definition

Strict reference-only `RCGReferenceEnvelope` schema and constructor (`Research/pyramid_graph_model/protocol/reference_envelope.py`; compat `mind_logistics.py`). Enforces Write-Before-Send into the Central Active `Reflective Call Graph` Hub (`[0_5_0]`) so internal module and `M2` liaison handoffs transmit strictly `@rcg/...` node identifiers rather than raw copied prose, code strings, test strings, failure tracebacks, or ad-hoc side-channel payload dicts.

## write_before_send_and_outer_doors

1. **Uniform `RCGReferenceEnvelope` Fields:** Carries `sender_ref`/`sender_module`, `receiver_ref`/`receiver_module`, `target_ref`, `ref_ids` (list of `@rcg/...` IDs), `relation`/`intent`, and optional `control_ref` pointing to an `@rcg/ops/...` scheduling/budget node.
2. **Write-Before-Send Rule:** A module cannot communicate any specification rule, glossary term, isolated `@rcg/input_analysis/data/*` artifact, `M2` `@rcg/ops/*` state, planned component, draft code, test suite, `CONFLICT_FLAGGED_M3B_VS_M3C` dispute, or `M4` empirical verdict/traceback unless it first writes that artifact as a proper RCG node + typed `RCGConnector` edge + certainty score + live 48-layer KV handle in `[0_5_0]`.
3. **Only Two Outer-Door Exceptions:** Raw payload crossing is permitted solely at (a) `M1` entry (`[0_5_4_0]`) where external task input enters and is immediately ingested into Active RCG nodes before any internal envelope is emitted, and (b) `M5` exit (`[0_5_4_4]`) where settled RCG artifacts compile deterministically to disk or post-hoc Cloud Tower verification.

## co_node_boundaries

- **Upstream Premises:** Registered `@rcg/...` node IDs and `@rcg/ops/*` control nodes written into `[0_5_0]` (`reflective_call_graph`).
- **Co-Nodes:** Validated and dereferenced by `dereference_and_validation` (`[0_5_1_1]`).
- **Downstream Dependents:** Used as the exclusive internal handoff format across `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` (`[0_5_4]`).

## design

```yaml
inline:
  RCGReferenceEnvelope:
    designation: code (class)
    description: "Immutable reference-only handoff packet carrying sender_ref/sender_module, receiver_ref/receiver_module, target_ref, ref_ids, relation/intent, and optional control_ref."
  build_reference_envelope:
    designation: code (function)
    description: "Constructs and pre-validates an RCGReferenceEnvelope referencing registered @rcg/... Hub nodes after Write-Before-Send."
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (compat: `Research/pyramid_graph_model/mind_logistics.py`).
