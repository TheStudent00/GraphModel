---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.strip_eta_from_payload
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: strip_eta_from_payload
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_6_strip_eta_from_payload/CORE_0_5_1_0_6_strip_eta_from_payload.md
super_node:
    name: reference_envelope
    path: ../CORE_0_5_1_0_reference_envelope.md
sub_nodes: []
---

# CORE 0_5_1_0_6 — strip_eta_from_payload

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.strip_eta_from_payload
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reference_envelope](../CORE_0_5_1_0_reference_envelope.md)

## sub_nodes

*(none yet)*

## definition

Recursively returns a non-mutating copy of nested dicts, lists, tuples, and strings with ETA/budget keys matching `_ETA_REF_SEGMENT_RE` removed and string phrases scrubbed via `strip_eta_from_text`.

## algorithm_steps

1. If `isinstance(obj, dict)`: construct a new dict keeping only `(key, strip_eta_from_payload(val))` pairs where `key` is NOT a `str` matching `_ETA_REF_SEGMENT_RE` (`eta`, `eta_build`, `eta_debug`, `eta_ticks`, `buffer`, `buffer_ticks`, `budget`, `budget_buffer`, `turn_budget`, `hidden_budget`, `turns_remaining`, `chronology_gate`).
2. If `isinstance(obj, list)`: return `[strip_eta_from_payload(item) for item in obj]`.
3. If `isinstance(obj, tuple)`: return `tuple(strip_eta_from_payload(item) for item in obj)`.
4. If `isinstance(obj, str)`: return `strip_eta_from_text(obj)`.
5. Otherwise return `obj` unchanged (preserving ints, floats, booleans, `None`).

## edge_cases_and_invariants

- Strictly non-mutating: never alters shared Hub dictionaries stored inside `TwoRCGBridge` (`[0_5_0_0]`).
- Preserves container structure across nested dicts, lists, and tuples while preventing indirect ETA/budget leakage through `@rcg/ops/*` `control_state` into `code_builder` (`M3`).

## design

```yaml
inputs:
  - name: obj
    type: Any
    description: "Arbitrary nested dict/list/tuple/str control payload to sanitize."
outputs:
  name: scrubbed_copy
  type: Any
  description: "Deep non-mutating copy with ETA/budget keys removed and string values scrubbed."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.strip_eta_from_text
    name: strip_eta_from_text
    contract: "Scrubs string leaves encountered during recursive traversal."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.dereference_envelope_bundle
    name: dereference_envelope_bundle
    contract: "Scrubs control_state whenever envelope.receiver_module == 'code_builder'."
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (`strip_eta_from_payload`, `_ETA_REF_SEGMENT_RE`).
