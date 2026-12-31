---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: M3CTestAuthorPyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_2_m3c_test_authoring/node_0_5_4_2_2_0_M3CTestAuthorPyramid/CORE_0_5_4_2_2_0_M3CTestAuthorPyramid.md
super_node:
    name: m3c_test_authoring
    path: ../CORE_0_5_4_2_2_m3c_test_authoring.md
sub_nodes:
    - name: author_node_io_cases
      path: node_0_5_4_2_2_0_0_author_node_io_cases/CORE_0_5_4_2_2_0_0_author_node_io_cases.md
    - name: build_scoped_spec_pyramid
      path: node_0_5_4_2_2_0_1_build_scoped_spec_pyramid/CORE_0_5_4_2_2_0_1_build_scoped_spec_pyramid.md
---

# CORE 0_5_4_2_2_0 — M3CTestAuthorPyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid
- **level:** 5
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3c_test_authoring](../CORE_0_5_4_2_2_m3c_test_authoring.md)

## sub_nodes

- [author_node_io_cases](node_0_5_4_2_2_0_0_author_node_io_cases/CORE_0_5_4_2_2_0_0_author_node_io_cases.md) — Dereferences an inbound `RCGReferenceEnvelope` carrying `M3A`'s updated `@rcg/plan/<nid>`, queries `ActiveRCGCircuit` directly (zero raw-dict bypass) for specification rules, ratified `PlanPlan` interface metadata, `co-node` interface connectors, `M1` `@rcg/input_analysis/data/*` artifacts, and propagated `circuit.received_context` (without feeding `M3B`'s raw logic body into test generation, preserving independent behavioral testing), authors executable behavioral `IO_CASES` / `def test_*():` for top-level entrypoints and behavioral helper `sub_node`s (using explicit owning-class instantiation via `owner_class` + `init_args`/`init_kwargs` or `OwnerClass(...)` whenever the ratified `PlanPlan` node declares a stateful/owning class method, and excluding pure exception classes), commits authored suites and explicit `CONFLICT_FLAGGED_M3B_VS_M3C` conflict nodes plus `m3b_vs_m3c_conflict` connectors to `[0_5_0]`, and returns strictly `@rcg/...` references via `RCGReferenceEnvelope`.
- [build_scoped_spec_pyramid](node_0_5_4_2_2_0_1_build_scoped_spec_pyramid/CORE_0_5_4_2_2_0_1_build_scoped_spec_pyramid.md) — Scopes single-node test authoring strictly to the target node's own logical specification handle(s), the global `M1` apex handle, `1`-hop `co-node` interface connectors, and matching isolated `M1` verbatim data nodes (`@rcg/input_analysis/data/*`), reserving multi-section `UP -> DOWN` canonical `V6`/`B3`/`E4b` pyramids strictly for genuine multi-section targets so single-section nodes never trigger redundant fan-out.

## definition

Stateful `M3C` test authoring engine coordinating `LosslessTrinity` State and Context cores (`[0_5_2_2]`), deterministic AST test validation (`validate_emitted_io_cases`), Hub-backed `ActiveRCGCircuit` queries, and reference-only `RCGReferenceEnvelope` replies. Maintains content-addressed suite caches keyed by specification digest, node signature, `co-node` interfaces, and forbidden-symbol isolation sets so repeated verification waves avoid redundant GPU generation calls while preserving fresh `ActiveRCGCircuit` conflict writes.

## class_state_and_contracts

- **Trinity Configuration:** Initializes `LosslessTrinity(module_name="code_implementation.m3c_test_author", section_size=max(120, section_size), local_depth=1, recurrent_steps=max(1, recurrent_steps))` and clamps `max_retries = max(0, int(max_retries))`.
- **Suite Caches:** Keeps `_test_cache: Dict[str, M3CTestSuiteArtifact]` keyed by SHA-256[:24] of canonicalized request metadata, plus `_node_suite_cache: Dict[str, M3CTestSuiteArtifact]` keyed by `<spec_digest>::<node_name>` for reuse across bottom-up wave assembly without re-encoding.
- **Exception & Structural Exclusion:** Never synthesizes `IO_CASES` for pure exception classes or component-class wrappers (`is_exception_node`, `is_component_class_node`), reserving behavioral suites for callable functions and behavioral helper `sub_node` methods.
- **Direct Circuit & Conflict Ownership:** All specification grounding and conflict tracking flow directly through `ActiveRCGCircuit` (`[0_5_0_2]`) and `RCGConnectorRegistry` (`[0_5_0_1]`) rather than raw Python dictionaries passed off-hub.

## design

```yaml
inputs:
  - name: max_retries
    type: int
    default: "1"
    kw_only: true
    description: "Maximum regeneration retries on syntax error or duplicate IO_CASES emission."
  - name: recurrent_steps
    type: int
    default: "2"
    kw_only: true
    description: "Recurrent depth applied across LosslessMultiBasisPyramid UP and DOWN mix passes."
  - name: section_size
    type: int
    default: "480"
    kw_only: true
    description: "Character window size for LosslessTrinity section chunking."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity
    name: trinity
    contract: "Supplies LosslessTrinity State, Context, and Service core primitives."
    description: "Provides recurrent latent folding when multi-section targets require UP/DOWN synthesis."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
    name: belief_revision
    contract: "record_m3b_vs_m3c_conflict"
    description: "Stores typed CONFLICT_FLAGGED_M3B_VS_M3C nodes and m3b_vs_m3c_conflict edges."
sub_nodes:
  - author_node_io_cases
  - build_scoped_spec_pyramid
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3c_test_authoring.py` (`M3CTestAuthorPyramid`).
