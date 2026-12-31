---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
node:
    name: communication_protocol
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/CORE_0_5_1_communication_protocol.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: reference_envelope
      path: node_0_5_1_0_reference_envelope/CORE_0_5_1_0_reference_envelope.md
    - name: dereference_and_validation
      path: node_0_5_1_1_dereference_and_validation/CORE_0_5_1_1_dereference_and_validation.md
---

# CORE 0_5_1 — communication_protocol

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol
- **level:** 2
- **status:** draft
- **designation:** grouping
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- [reference_envelope](node_0_5_1_0_reference_envelope/CORE_0_5_1_0_reference_envelope.md) — Strict reference-only `RCGReferenceEnvelope` schema, closed violation exception, URI normalizer, and Write-Before-Send constructor (`Research/pyramid_graph_model/protocol/reference_envelope.py`; compat `mind_logistics.py`).
- [dereference_and_validation](node_0_5_1_1_dereference_and_validation/CORE_0_5_1_1_dereference_and_validation.md) — Zero-LLM envelope validator, `O(1)` Dereference-on-Read gateway, strict logistics router, and stage transcript auditor (`Research/pyramid_graph_model/protocol/dereference_and_validation.py`; compat `mind_logistics.py`).

## definition

Strict reference-only inter-module messaging protocol (`RCGReferenceEnvelope`, Write-Before-Send, `O(1)` Dereference-on-Read, two outer-door exceptions, `M3` ETA reference firewall, and `assert_reference_only_envelope`) governing every handoff between the Central Active `Reflective Call Graph` Hub (`[0_5_0]`) and all modules (`[0_5_4]`).

## protocol_invariants

1. **Zero Side-Channel Payloads:** Every internal handoff across `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` and `M2`'s three `local_depth=0` liaisons MUST travel as an immutable `RCGReferenceEnvelope` carrying strictly registered `@rcg/...` URIs and closed routing tokens.
2. **Write-Before-Send + `O(1)` Dereference-on-Read:** Senders write artifacts, connectors, certainty coordinates, and live 48-layer KV handles into `[0_5_0]` first; receivers dereference URIs locally in memory via `dereference_envelope_bundle` with zero GPU overhead.
3. **Two Outer-Door Exceptions Only:** Raw external input enters solely at `M1` (`m1_entry`) and settled compiled artifacts exit solely at `M5` (`m5_exit`).
4. **Full Folder-Backed Leaf Coverage:** Every class, exception, method, and function in Pillar 1 carries its own `CORE`/`CHECK`/`PROGRESS` folder (`0` `has_core: false`, `0` `inline:`).
5. **Non-Circular Import Strategy:** `reference_envelope.py` (`[0_5_1_0]`) has zero top-level runtime imports from `dereference_and_validation.py` (`[0_5_1_1]`); `dereference_and_validation.py` imports from `reference_envelope.py` at module top level, while `build_reference_envelope` (and `RCGReferenceEnvelope.from_audit_dict`) performs a lazy function-local import (`from .dereference_and_validation import assert_reference_only_envelope`) inside the function body to prevent circular import cycles.

## design

```yaml
sub_nodes:
  - reference_envelope
  - dereference_and_validation
```
