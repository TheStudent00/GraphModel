---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.laboratory_liaison.LaboratoryLiaison
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: LaboratoryLiaison
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_1_m2_operations_coordination/node_0_5_4_1_2_laboratory_liaison/node_0_5_4_1_2_0_LaboratoryLiaison/CORE_0_5_4_1_2_0_LaboratoryLiaison.md
super_node:
    name: laboratory_liaison
    path: ../CORE_0_5_4_1_2_laboratory_liaison.md
sub_nodes:
    - name: dispatch_m4_reference_envelope
      path: node_0_5_4_1_2_0_0_dispatch_m4_reference_envelope/CORE_0_5_4_1_2_0_0_dispatch_m4_reference_envelope.md
---

# CORE 0_5_4_1_2_0 — LaboratoryLiaison

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m2_operations_coordination.laboratory_liaison.LaboratoryLiaison
- **level:** 5
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [laboratory_liaison](../CORE_0_5_4_1_2_laboratory_liaison.md)

## sub_nodes

- [dispatch_m4_reference_envelope](node_0_5_4_1_2_0_0_dispatch_m4_reference_envelope/CORE_0_5_4_1_2_0_0_dispatch_m4_reference_envelope.md) — Constructs, validates, and dispatches `RCGReferenceEnvelope` packets referencing candidate code, `M3C` `IO_CASES`, and `M1` `@rcg/input_analysis/data/*` nodes to zero-LLM `M4`, returning verdict/blame `@rcg/...` refs.

## definition

Dedicated `local_depth=0` `laboratory_liaison` class (`Research/pyramid_graph_model/mind/m2/laboratory_liaison.py`) owning a single `LosslessMultiBasisPyramid(section_size=480, local_depth=0, pyramid_basis="2d", module_identity="operations_coordinating.lab_liaison", recurrent_steps=2)` instance. Bridges `M2` wave scheduling with strictly zero-LLM `M4` (`PerNodeLabVerifier` + `GeneralLabVerifier`) using only validated `RCGReferenceEnvelope` packets.

## liaison_architecture

1. **Zero-LLM Boundary Preservation:** `LaboratoryLiaison` performs `Global-Up`/`Global-Down` coordinate-only projection (`local_depth == 0`) on `M2`'s side and NEVER triggers LLM calls inside `M4`; `M4` receives strictly `@rcg/...` URIs to dereference mechanically.
2. **Fixture & Test Provenance Pairing:** Bundles both `M3C`-authored test refs and `M1`-isolated `@rcg/input_analysis/data/*` refs alongside the candidate implementation URI so `M4` tests every node against verbatim ground-truth data.

## design

```yaml
bases: []
inputs:
  - name: local_depth
    type: int
    default: "0"
    description: "Enforced 0 for single-step Global-Up/Down liaison routing to M4."
  - name: pyramid_basis
    type: str
    default: "'2d'"
    description: "Projection basis used by the liaison's LosslessMultiBasisPyramid."
  - name: recurrent_steps
    type: int
    default: "2"
    description: "Recurrent steps for liaison anchor projection."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification
    name: m4_laboratory_verification
    contract: "Executes zero-LLM verification over dereferenced candidate code, M3C IO_CASES, and M1 data nodes."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: "Produces registered verdict and blames_sub_node refs returned through LaboratoryLiaison."
sub_nodes:
  - dispatch_m4_reference_envelope
```

Phase B target: `Research/pyramid_graph_model/mind/m2/laboratory_liaison.py` (`LaboratoryLiaison`).
