---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: implementation_liaison
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_1_implementation_liaison/CORE_0_5_4_1_1_implementation_liaison.md
super_node:
    name: m2_operations_coordination
    path: ../CORE_0_5_4_1_m2_operations_coordination.md
sub_nodes:
    - name: ImplementationLiaison
      path: node_0_5_4_1_1_0_ImplementationLiaison/CORE_0_5_4_1_1_0_ImplementationLiaison.md
---

# CORE 0_5_4_1_1 — implementation_liaison

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m2_operations_coordination](../CORE_0_5_4_1_m2_operations_coordination.md)

## sub_nodes

- [ImplementationLiaison](node_0_5_4_1_1_0_ImplementationLiaison/CORE_0_5_4_1_1_0_ImplementationLiaison.md) — Dedicated `local_depth=0` `code_implementation_liaison` class (`Research/pyramid_graph_model/mind/m2/implementation_liaison.py`) wrapping a single `LosslessMultiBasisPyramid(section_size=480, local_depth=0, pyramid_basis="2d", module_identity="operations_coordinating.coder_liaison", recurrent_steps=2)` instance.

## definition

`M2` `code_implementation_liaison` module (`local_depth=0`, `Research/pyramid_graph_model/mind/m2/implementation_liaison.py`; compat `lossless_trinity_pyramid.py` `coder_liaison`). Executes single-step selective `Global-Up` / `Global-Down` projections between `M2` (`[0_5_4_1_0]`) and `M3A`/`M3B`/`M3C` (`[0_5_4_2]`), transmitting strictly `RCGReferenceEnvelope` packets validated by `assert_reference_only_envelope` with hard `M3` ETA firewall enforcement.

## liaison_dispatch_contract

1. **Reference-Only `M3` Handoffs:** Every packet emitted to `M3A`, `M3B`, or `M3C` carries strictly `target_ref`, `ref_ids` (spec, `@rcg/input_analysis/data/*`, prior handles, `CONFLICT_FLAGGED_M3B_VS_M3C`, and `blames_sub_node` `@rcg/...` URIs), and non-ETA `control_ref` -> `@rcg/ops/wave_queue` (or `None`).
2. **ETA Firewall Enforcement:** Rejects or scrubs any `@rcg/ops/budget` / `@rcg/ops/chronology` URI before `MindLogisticsBus.route_logistics_envelope` runs so `M3` never observes hidden turn budgets.

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.build_reference_envelope
    name: build_reference_envelope
    contract: "Constructs frozen M2 -> M3 RCGReferenceEnvelope packets with liaison='implementation_liaison'."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation
    name: m3_code_implementation
    contract: "Target receiver subsystem (M3A, M3B, M3C) consuming dereferenced @rcg/... subgraphs."
sub_nodes:
  - ImplementationLiaison
```

Phase B target: `Research/pyramid_graph_model/mind/m2/implementation_liaison.py`.
