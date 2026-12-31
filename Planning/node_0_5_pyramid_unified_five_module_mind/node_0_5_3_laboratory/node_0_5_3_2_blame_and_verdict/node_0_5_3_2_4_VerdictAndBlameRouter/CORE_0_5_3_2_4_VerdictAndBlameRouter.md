---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: VerdictAndBlameRouter
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_2_blame_and_verdict/node_0_5_3_2_4_VerdictAndBlameRouter/CORE_0_5_3_2_4_VerdictAndBlameRouter.md
super_node:
    name: blame_and_verdict
    path: ../CORE_0_5_3_2_blame_and_verdict.md
sub_nodes:
    - name: stamp_rung0_observation
      path: node_0_5_3_2_4_0_stamp_rung0_observation/CORE_0_5_3_2_4_0_stamp_rung0_observation.md
    - name: route_implicated_subnode_blame
      path: node_0_5_3_2_4_1_route_implicated_subnode_blame/CORE_0_5_3_2_4_1_route_implicated_subnode_blame.md
---

# CORE 0_5_3_2_4 — VerdictAndBlameRouter

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [blame_and_verdict](../CORE_0_5_3_2_blame_and_verdict.md)

## sub_nodes

- [stamp_rung0_observation](node_0_5_3_2_4_0_stamp_rung0_observation/CORE_0_5_3_2_4_0_stamp_rung0_observation.md) — Zero-LLM method on `VerdictAndBlameRouter` (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) that commits verified empirical `(input -> output / exception)` observation nodes (`@rcg/lab/observation/<node_id>/r<round_idx>`) into `TwoRCGBridge` (`[0_5_0_0]`) and `ActiveRCGCircuit` (`[0_5_0_2]`) at sacred `Rung 0` (`DIRECT=1.00`, strictly isolated from advisory `M3A` diagnoses at `DIRECT=0.30`).
- [route_implicated_subnode_blame](node_0_5_3_2_4_1_route_implicated_subnode_blame/CORE_0_5_3_2_4_1_route_implicated_subnode_blame.md) — Zero-LLM method on `VerdictAndBlameRouter` (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) that attributes a failing `super_node` execution trace, Repair Report diagnosis, or `localize_failing_symbols` (`[0_5_3_2_3]`) output to culprit invoked `sub_node` helpers while excluding exception classes (`[0_5_3_2_1]`) and honoring verified-node shields.

## definition

Active `Reflective Call Graph` (`RCG`) verdict committer and typed connector blame router (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) implementing strict Write-Before-Send into `[0_5_0]` (`TwoRCGBridge`, `ActiveRCGCircuit`, and `RCGConnectorRegistry`) and returning strictly `@rcg/...` references validated by `assert_reference_only_envelope` (`[0_5_1_1]`). Operates with `m4_llm_calls == 0` while bridging tier classification (`[0_5_3_2_2]`), fault localization (`[0_5_3_2_3]`), and `LabVerdict` construction (`[0_5_3_2_0]`).

## rcg_reads_and_writes

- **Reads:** Reads `WarmHeader` entries, continuum parameters (`alpha`, `num_rungs`), prior node outcomes, and `sub_node` dependency bindings from `TwoRCGBridge` (`[0_5_0_0]`), `RCGConnectorRegistry` (`[0_5_0_1]`), and `ActiveRCGCircuit` (`[0_5_0_2]`).
- **Writes:** Persists `@rcg/lab/observation/<node_id>/r<round_idx>`, `@rcg/lab/proposal/<node_id>/r<round_idx>`, `@rcg/lab/blame/<super_id>/<sub_id>`, and `@rcg/lab/conflict/<node_id>/<idx>` nodes plus typed `blames_sub_node`, `depends_on`, and `conflicts_with` `RCGConnector` edges into `[0_5_0]` before constructing any `RCGReferenceEnvelope`.

## algorithm_and_logic

1. Bind `TwoRCGBridge`, `ActiveRCGCircuit`, `RCGConnectorRegistry`, and stepping-sine hyperparameters (`alpha`, `num_rungs`) at initialization (`m4_llm_calls = 0`).
2. Expose `stamp_rung0_observation` (`[0_5_3_2_4_0]`) to classify the execution result via `classify_structural_vs_behavioral_tier` (`[0_5_3_2_2]`), evaluate `compute_stepping_sine_continuum` (`[0_5_0_3]`), stamp sacred `Rung 0` (`DIRECT=1.00`) vs. structural-only (`DIRECT=0.50`) nodes into `[0_5_0_0]` / `[0_5_0_2]`, invoke `belief_revision` (`[0_5_0_4]`) on refutation, and persist `ProposeGlobalUpdate`.
3. Expose `route_implicated_subnode_blame` (`[0_5_3_2_4_1]`) to resolve culprit non-exception, non-shielded `sub_node` helpers via `localize_failing_symbols` (`[0_5_3_2_3]`), write `@rcg/lab/blame/...` and `@rcg/lab/conflict/...` nodes plus `blames_sub_node`, `depends_on`, and `conflicts_with` edges into `[0_5_0_1]` / `[0_5_0_2]`, and return `@rcg/...` refs.
4. Assemble `LabVerdict` (`[0_5_3_2_0]`) carrying `verdict_rcg_ref`, `implicated_subnode_refs`, and a `build_reference_envelope` (`[0_5_1_0]`) packet validated by `assert_reference_only_envelope` (`[0_5_1_1]`).

## edge_cases_and_invariants

- **Write-Before-Send Ordering:** Every `@rcg/...` URI referenced in `outbound_envelope` MUST exist in `ActiveRCGCircuit` (`[0_5_0_2]`) prior to envelope validation and return.
- **No Raw Side-Channel Payloads:** Outbound envelopes MUST NOT embed source code strings, test suites, or raw tracebacks; only registered `@rcg/...` references cross module boundaries.
- **Advisory vs. Empirical Separation:** `Rung 0` observations written by `VerdictAndBlameRouter` always record `DIRECT=1.00` (or `0.50` for `structural_only`), never colliding with advisory `M3A` structural diagnoses (`DIRECT=0.30`).
- **Zero-LLM Purity:** Zero neural generation calls are permitted anywhere inside `VerdictAndBlameRouter` (`m4_llm_calls == 0`).

## co_node_boundaries

- **Upstream Premises:** Execution and solver outcomes from `code_runner` (`[0_5_3_0]`) and `mechanical_solvers` (`[0_5_3_1]`); tier and localization results from `[0_5_3_2_2]` and `[0_5_3_2_3]`.
- **Co-Nodes:** Commits artifacts into `[0_5_0_0]`, `[0_5_0_1]`, `[0_5_0_2]`, `[0_5_0_3]`, and `[0_5_0_4]`; validates envelopes with `[0_5_1_0]` and `[0_5_1_1]`.
- **Downstream Dependents:** Constructs `LabVerdict` (`[0_5_3_2_0]`) returned by `m4_laboratory_verification` (`[0_5_4_3]`) to `laboratory_liaison` (`[0_5_4_1_2]`).

## design

```yaml
bases: []
inputs:
  - name: bridge
    type: Any
    description: TwoRCGBridge instance from [0_5_0_0] synchronizing RCG 1 archive and RCG 2 vault handles.
  - name: circuit
    type: Optional[Any]
    default: null
    description: ActiveRCGCircuit instance from [0_5_0_2]; defaults to bridge.circuit when omitted.
  - name: connector_registry
    type: Optional[Any]
    default: null
    description: RCGConnectorRegistry instance from [0_5_0_1] storing typed blames_sub_node, depends_on, and conflicts_with connectors.
  - name: alpha
    type: float
    default: 0.35
    kw_only: true
    kind: kw_only
    description: Stepping-sine continuum modulation parameter inherited from TwoRCGBridge when present.
  - name: num_rungs
    type: int
    default: 4
    kw_only: true
    kind: kw_only
    description: Number of certainty continuum terraces (Rung 0 through Rung 3).
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
    name: node
    contract: TwoRCGBridge
    description: Registers RCG observation, proposal, blame, and conflict artifacts in RCG 1 and RCG 2.
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
    name: connector
    contract: RCGConnectorRegistry / RCGConnector
    description: Stores typed blames_sub_node, depends_on, and conflicts_with connector bindings.
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: ActiveRCGCircuit
    description: Commits live observation, blame, and conflict nodes and edges prior to dispatch.
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation
    name: dereference_and_validation
    contract: assert_reference_only_envelope
    description: Enforces reference-only @rcg/... outbound RCGReferenceEnvelope payloads.
sub_nodes:
  - stamp_rung0_observation
  - route_implicated_subnode_blame
```

Phase B target: `Research/pyramid_graph_model/laboratory/blame_and_verdict.py` (compat: `Research/pyramid_graph_model/per_node_lab_verifier.py`).
