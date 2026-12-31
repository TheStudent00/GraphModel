---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_module_id
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: normalize_module_id
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_0_reference_envelope/node_0_5_1_0_4_normalize_module_id/CORE_0_5_1_0_4_normalize_module_id.md
super_node:
    name: reference_envelope
    path: ../CORE_0_5_1_0_reference_envelope.md
sub_nodes: []
---

# CORE 0_5_1_0_4 — normalize_module_id

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_module_id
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

Normalizes a module name or alias to its canonical module identifier in `CANONICAL_MODULES` (`input_analysis`, `operations_coordinating`, `code_builder`, `laboratory`, `final_delivery`, `mindseye`), raising `ValueError` on non-`str` inputs or unknown identifiers.

## canonical_modules_and_aliases

`CANONICAL_MODULES`: `frozenset({"input_analysis", "operations_coordinating", "code_builder", "laboratory", "final_delivery", "mindseye"})`.

`MODULE_ALIASES` mapping (`module_name.strip().lower()` -> canonical ID):

| Alias Key(s) | Canonical Module ID |
|---|---|
| `m1`, `input_analysis` | `input_analysis` |
| `m2`, `operations_coordinating`, `coordinator` | `operations_coordinating` |
| `m3`, `m3a`, `m3b`, `m3c`, `code_builder`, `code_implementation` | `code_builder` |
| `m4`, `lab`, `laboratory` | `laboratory` |
| `m5`, `delivery`, `final_delivery` | `final_delivery` |
| `mindseye` | `mindseye` |

## algorithm_steps

1. Check `isinstance(module_name, str)`; if false, raise `ValueError(f"Module name must be a string, got {type(module_name).__name__}")`.
2. Compute `key = module_name.strip().lower()`.
3. If `key in MODULE_ALIASES`, return `MODULE_ALIASES[key]`.
4. Otherwise raise `ValueError(f"Unknown module identifier: {module_name!r}")`.

## design

```yaml
inputs:
  - name: module_name
    type: str
    description: "Module identifier or short alias (case-insensitive, trimmed)."
outputs:
  name: canonical_module_id
  type: str
  description: "Canonical module identifier in CANONICAL_MODULES."
raises:
  - type: ValueError
    description: "Raised when module_name is not a str or is absent from MODULE_ALIASES."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope
    name: build_reference_envelope
    contract: "Normalizes sender_module and receiver_module and maps ValueError into INVALID_MODULE_ID."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.get_contacts
    name: get_contacts
    contract: "Normalizes module_id before looking up authorized direct contacts."
```

Phase B target: `Research/pyramid_graph_model/protocol/reference_envelope.py` (`normalize_module_id`, `CANONICAL_MODULES`, `MODULE_ALIASES`).
