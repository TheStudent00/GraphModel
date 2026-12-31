---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison.ImplementationLiaison
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: ImplementationLiaison
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_1_implementation_liaison/node_0_5_4_1_1_0_ImplementationLiaison/CORE_0_5_4_1_1_0_ImplementationLiaison.md
super_node:
    name: implementation_liaison
    path: ../CORE_0_5_4_1_1_implementation_liaison.md
sub_nodes:
    - name: dispatch_m3_reference_envelope
      path: node_0_5_4_1_1_0_0_dispatch_m3_reference_envelope/CORE_0_5_4_1_1_0_0_dispatch_m3_reference_envelope.md
---

# CORE 0_5_4_1_1_0 — ImplementationLiaison

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.implementation_liaison.ImplementationLiaison
- **level:** 5
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [implementation_liaison](../CORE_0_5_4_1_1_implementation_liaison.md)

## sub_nodes

- [dispatch_m3_reference_envelope](node_0_5_4_1_1_0_0_dispatch_m3_reference_envelope/CORE_0_5_4_1_1_0_0_dispatch_m3_reference_envelope.md) — Constructs, validates (`assert_reference_only_envelope`), and dispatches `RCGReferenceEnvelope` packets (`target_ref`, `ref_ids`, `control_ref -> @rcg/ops/...`) to `M3A`, `M3B`, or `M3C`.

## definition

Dedicated `local_depth=0` `code_implementation_liaison` class (`Research/pyramid_graph_model/mind/m2/implementation_liaison.py`) wrapping a single `LosslessMultiBasisPyramid(section_size=480, local_depth=0, pyramid_basis="2d", module_identity="operations_coordinating.coder_liaison", recurrent_steps=2)` instance. Performs strictly selective `Global-Up` / `Global-Down` projections and routes `M2 <-> M3A/M3B/M3C` work orders exclusively as validated `RCGReferenceEnvelope` packets.

## liaison_architecture

1. **Zero Local Decomposition (`local_depth == 0`):** Enforces `local_depth=0` at construction time so the liaison never introduces an intermediate reasoning tree between `M2` and `M3`; it transmits only focal `@rcg/...` subgraph anchors.
2. **Stage-Aware Intent Mapping:** Maps `M3A` (`plan_architecture`), `M3B` (`implement_node` / `repair_node`), and `M3C` (`author_tests`) onto closed `ALLOWED_ENVELOPE_RELATIONS` and `ALLOWED_ENVELOPE_INTENTS` tokens.

## design

```yaml
bases: []
inputs:
  - name: local_depth
    type: int
    default: "0"
    description: "Must equal 0 for strict Global-Up/Global-Down liaison behavior."
  - name: pyramid_basis
    type: str
    default: "'2d'"
    description: "Basis configuration for the underlying LosslessMultiBasisPyramid."
  - name: recurrent_steps
    type: int
    default: "2"
    description: "Recurrent steps used when projecting the compact RCG handle."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid
    name: pyramid
    contract: "Supplies LosslessMultiBasisPyramid(local_depth=0) for single-step Global-Up/Down projection."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation
    name: m3_code_implementation
    contract: "Consumes dispatched RCGReferenceEnvelope packets across M3A, M3B, and M3C."
sub_nodes:
  - dispatch_m3_reference_envelope
```

Phase B target: `Research/pyramid_graph_model/mind/m2/implementation_liaison.py` (`ImplementationLiaison`).
