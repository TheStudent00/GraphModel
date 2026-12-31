---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.get_contacts
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: get_contacts
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_1_communication_protocol/node_0_5_1_1_dereference_and_validation/node_0_5_1_1_3_MindLogisticsBus/node_0_5_1_1_3_1_get_contacts/CORE_0_5_1_1_3_1_get_contacts.md
super_node:
    name: MindLogisticsBus
    path: ../CORE_0_5_1_1_3_MindLogisticsBus.md
sub_nodes: []
---

# CORE 0_5_1_1_3_1 — get_contacts

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.MindLogisticsBus.get_contacts
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [MindLogisticsBus](../CORE_0_5_1_1_3_MindLogisticsBus.md)

## sub_nodes

*(none yet)*

## definition

Returns the authorized direct-contact receiver `FrozenSet[str]` for a given module identifier or alias from `self.contacts`.

## algorithm_steps

1. Normalize `module_id` via `normalize_module_id(module_id)`.
2. Wrap any `ValueError` raised by `normalize_module_id` into `ReferenceOnlyViolationError(str(exc), violation_code="INVALID_MODULE_ID", offending_field="module_id", offending_value_preview=repr(module_id))`.
3. Return `self.contacts.get(canon, frozenset())`.

## design

```yaml
inputs:
  - name: self
    type: MindLogisticsBus
    description: "Logistics bus instance holding contacts table."
  - name: module_id
    type: str
    description: "Canonical module identifier or alias."
outputs:
  name: authorized_receivers
  type: FrozenSet[str]
  description: "Authorized direct-contact canonical module IDs for module_id."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised with INVALID_MODULE_ID if module_id cannot be normalized."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_module_id
    name: normalize_module_id
    contract: "Normalizes aliases before looking up self.contacts."
```

Phase B target: `Research/pyramid_graph_model/protocol/dereference_and_validation.py` (`MindLogisticsBus.get_contacts`).
