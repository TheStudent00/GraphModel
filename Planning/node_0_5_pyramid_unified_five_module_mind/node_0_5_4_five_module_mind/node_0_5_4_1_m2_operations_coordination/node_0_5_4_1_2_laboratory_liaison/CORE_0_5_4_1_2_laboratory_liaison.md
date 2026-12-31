---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.laboratory_liaison
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: laboratory_liaison
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_2_laboratory_liaison/CORE_0_5_4_1_2_laboratory_liaison.md
super_node:
    name: m2_operations_coordination
    path: ../CORE_0_5_4_1_m2_operations_coordination.md
sub_nodes:
    - name: LaboratoryLiaison
      designation: code (class)
      has_core: false
    - name: dispatch_m4_reference_envelope
      designation: code (method)
      has_core: false
---

# CORE 0_5_4_1_2 — laboratory_liaison

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.laboratory_liaison
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m2_operations_coordination](../CORE_0_5_4_1_m2_operations_coordination.md)

## sub_nodes

- LaboratoryLiaison — code (class) *(has_core: false)*
- dispatch_m4_reference_envelope — code (method) *(has_core: false)*

## definition

`M2` `laboratory_liaison` (`local_depth=0`, `Research/pyramid_graph_model/mind/m2/laboratory_liaison.py`). Dispatches strictly `RCGReferenceEnvelope` packets referencing candidate implementations, `M3C` `IO_CASES`, and `M1` `@rcg/input_analysis/data/*` nodes to zero-LLM `M4` (`[0_5_4_3]`), returning verdict and blame `@rcg/...` refs.

## liaison_dispatch_contract

1. **Reference-Only `M4` Handoffs:** Transmits strictly `@rcg/...` candidate, test, and data refs plus `control_ref` -> `@rcg/ops/...` validated by `assert_reference_only_envelope`, preserving zero-LLM `M4` isolation.

## design

```yaml
inline:
  LaboratoryLiaison:
    designation: code (class)
    description: "Dedicated local_depth=0 liaison routing M2 <-> M4 Laboratory verification requests via strictly reference-only envelopes."
  dispatch_m4_reference_envelope:
    designation: code (method)
    description: "Dispatches a validated RCGReferenceEnvelope pointing to candidate code, M3C tests, and M1 data nodes to zero-LLM M4."
```

Phase B target: `Research/pyramid_graph_model/mind/m2/laboratory_liaison.py`.
