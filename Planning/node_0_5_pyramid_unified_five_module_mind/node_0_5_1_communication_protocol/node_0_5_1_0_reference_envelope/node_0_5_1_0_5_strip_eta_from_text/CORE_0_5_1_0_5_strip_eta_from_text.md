---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.strip_eta_from_text
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: strip_eta_from_text
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_5_strip_eta_from_text/CORE_0_5_1_0_5_strip_eta_from_text.md
super_node:
    name: reference_envelope
    path: ../CORE_0_5_1_0_reference_envelope.md
sub_nodes: []
---

# CORE 0_5_1_0_5 — strip_eta_from_text

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.strip_eta_from_text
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

Removes ETA and budget tokens or `key=value` / `key: value` phrases from diagnostic strings via `_ETA_TEXT_RE` and collapses repeated ASCII spaces.

## algorithm_steps

1. If `not isinstance(text, str)`, return `""`.
2. Substitute all matches of `_ETA_TEXT_RE` (`eta_build`, `eta_debug`, `eta_ticks`, `eta`, `budget_buffer`, `turn_budget`, `hidden_budget`, `turns_remaining`, `buffer_ticks`, `chronology_gate`, `budget`, with optional `[:=]` value) with `""`.
3. Collapse consecutive spaces (`re.sub(r" {2,}", " ", scrubbed).strip()`) and return the scrubbed string.

## edge_cases_and_invariants

- Case-insensitive match with negative lookbehind/lookahead on `[A-Za-z0-9]` so normal identifier substrings are preserved while ETA/budget tokens and assignments are stripped cleanly.
- Pure, deterministic, zero-I/O helper safe on non-`str` inputs.

## design

```yaml
inputs:
  - name: text
    type: str
    description: "Diagnostic or string value to scrub of ETA/budget tokens and assignments."
outputs:
  name: scrubbed_text
  type: str
  description: "Sanitized text with ETA/budget tokens removed and double spaces collapsed."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.ReferenceOnlyViolationError.to_audit_dict
    name: to_audit_dict
    contract: "Scrubs violation messages and previews before writing to audit records."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.strip_eta_from_payload
    name: strip_eta_from_payload
    contract: "Applies strip_eta_from_text recursively across string leaf values."
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (`strip_eta_from_text`, `_ETA_TEXT_RE`).
