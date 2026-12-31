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
      path: node_0_5_4_1_2_0_LaboratoryLiaison/CORE_0_5_4_1_2_0_LaboratoryLiaison.md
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

- [LaboratoryLiaison](node_0_5_4_1_2_0_LaboratoryLiaison/CORE_0_5_4_1_2_0_LaboratoryLiaison.md) — Dedicated `local_depth=0` `laboratory_liaison` class (`Research/pyramid_graph_model/mind/m2/laboratory_liaison.py`) owning a single `LosslessMultiBasisPyramid(section_size=480, local_depth=0, pyramid_basis="2d", module_identity="operations_coordinating.lab_liaison", recurrent_steps=2)` instance.

## definition

`M2` `laboratory_liaison` module (`local_depth=0`, `Research/pyramid_graph_model/mind/m2/laboratory_liaison.py`; compat `lossless_trinity_pyramid.py` `lab_liaison`). Dispatches strictly `RCGReferenceEnvelope` packets pointing to candidate implementation nodes, `M3C`-authored `IO_CASES` nodes, and `M1`-isolated `@rcg/input_analysis/data/*` nodes to zero-LLM `M4` (`[0_5_4_3]`), receiving back strictly `@rcg/...` verdict and `blames_sub_node` refs.

## liaison_dispatch_contract

1. **Reference-Only `M4` Verification Handoffs:** Transmits strictly `@rcg/...` candidate code, test suite, and isolated fixture refs plus `control_ref` -> `@rcg/ops/wave_queue` validated by `assert_reference_only_envelope`, keeping zero-LLM `M4` completely isolated from raw prompt blobs.
2. **Symmetric Verdict/Blame Return:** Returns registered `@rcg/lab/verdict/*` and `@rcg/lab/blame/*` refs written by `M4` via Write-Before-Send so `M2` can immediately re-run `schedule_bottom_up_waves`.

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification
    name: m4_laboratory_verification
    contract: "Zero-LLM empirical laboratory verifying dereferenced candidate code against M3C IO_CASES and M1 data nodes."
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.assert_reference_only_envelope
    name: assert_reference_only_envelope
    contract: "Validates every M2 <-> M4 verification request and verdict/blame response envelope."
sub_nodes:
  - LaboratoryLiaison
```

Phase B target: `Research/pyramid_graph_model/mind/m2/laboratory_liaison.py`.
