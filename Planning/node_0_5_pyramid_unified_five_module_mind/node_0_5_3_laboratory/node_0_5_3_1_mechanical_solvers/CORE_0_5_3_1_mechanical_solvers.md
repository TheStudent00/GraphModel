---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: mechanical_solvers
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_1_mechanical_solvers/CORE_0_5_3_1_mechanical_solvers.md
super_node:
    name: laboratory
    path: ../CORE_0_5_3_laboratory.md
sub_nodes:
    - name: LeafWitness
      path: node_0_5_3_1_0_LeafWitness/CORE_0_5_3_1_0_LeafWitness.md
    - name: BranchHoleSpec
      path: node_0_5_3_1_1_BranchHoleSpec/CORE_0_5_3_1_1_BranchHoleSpec.md
    - name: MechanicalLeafSolveResult
      path: node_0_5_3_1_2_MechanicalLeafSolveResult/CORE_0_5_3_1_2_MechanicalLeafSolveResult.md
    - name: extract_worked_examples_for_board
      path: node_0_5_3_1_3_extract_worked_examples_for_board/CORE_0_5_3_1_3_extract_worked_examples_for_board.md
    - name: MechanicalSolverBoard
      path: node_0_5_3_1_4_MechanicalSolverBoard/CORE_0_5_3_1_4_MechanicalSolverBoard.md
---

# CORE 0_5_3_1 — mechanical_solvers

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [laboratory](../CORE_0_5_3_laboratory.md)

## sub_nodes

- [LeafWitness](node_0_5_3_1_0_LeafWitness/CORE_0_5_3_1_0_LeafWitness.md) — Canonical deterministic `(input -> expected / observed / exception)` witness dataclass (`@dataclass`) with `__RCG_RAISE__:` sentinel encoding, strict float-tolerant equality, and lossless typed JSON round-trip conversion helpers.
- [BranchHoleSpec](node_0_5_3_1_1_BranchHoleSpec/CORE_0_5_3_1_1_BranchHoleSpec.md) — Typed synthesis hole contract (`@dataclass`) specifying the target callable signature, seed and abundant `LeafWitness` pools, preamble namespace, exported board predicates/partial terms, extra constants, and `@rcg/...` neighborhood context.
- [MechanicalLeafSolveResult](node_0_5_3_1_2_MechanicalLeafSolveResult/CORE_0_5_3_1_2_MechanicalLeafSolveResult.md) — Complete zero-LLM synthesis provenance, clean lowered Python output, CEGIS round telemetry, and 7-axis certainty record (`@dataclass`) returned by `MechanicalSolverBoard.dispatch_shared_solver_board`.
- [extract_worked_examples_for_board](node_0_5_3_1_3_extract_worked_examples_for_board/CORE_0_5_3_1_3_extract_worked_examples_for_board.md) — Deterministic AST-safe extractor gathering worked `(inputs -> expected / expected_exc)` examples from `M3C` `IO_CASES`, `M1` `@rcg/input_analysis/data/*` nodes, and `WITNESS_TABLE_JSON:` reports under the `>= 2` dispatch gate.
- [MechanicalSolverBoard](node_0_5_3_1_4_MechanicalSolverBoard/CORE_0_5_3_1_4_MechanicalSolverBoard.md) — Zero-LLM deterministic synthesis and witness-emission coordinator (`m4_llm_calls == 0`, `m3_calls == 0`) wrapping `AutoDataSynthesizer`, `SharedSolverBoard`, and `CyclicCoordinator` over `EUSolver`, `SyPet`, `Hoogle+`, and `Mechanical Frame Solver` with both in-process and Cloud Tower (`tower-submit`) execution support.

## definition

Zero-LLM mechanical data synthesis and cyclic solver board substrate (`Research/pyramid_graph_model/laboratory/mechanical_solvers.py`; compat `leaf_solver_witness_bridge.py` + `m4_lab_toolset.py`). Coordinates `AutoDataSynthesizer`, `SharedSolverBoard`, and `CyclicCoordinator` across `EUSolver`, `SyPet`, `Hoogle+`, and `Mechanical Frame Solver` (`m4_llm_calls == 0`, `m3_calls == 0`), lowers `__RCG_RAISE__:` exception sentinels into clean `raise` statements without unconditional Round-0 `_step_k` rewriting, commits sacred `Rung 0` distinguishing witnesses and board discoveries into `ActiveRCGCircuit` (`[0_5_0_2]`) via Write-Before-Send, and emits strictly `@rcg/...` references.

## rcg_reads_and_writes

- **Reads:** Dereferences target contracts, `M3C` `IO_CASES`, `M1` `@rcg/input_analysis/data/*` worked-example nodes, one-hop `co-node` signatures, and prior `WITNESS_TABLE_JSON:` reports from `TwoRCGBridge` (`[0_5_0_0]`) and `ActiveRCGCircuit` (`[0_5_0_2]`).
- **Writes:** Commits sacred `Rung 0` witness nodes (`@rcg/lab/witness/<node_id>/<sha>`), `CallableProfile`, `NegativeConstraint`, `TreeTrimmingRecord`, and verified candidate bodies onto `ActiveRCGCircuit` (`[0_5_0_2]`), plus typed `evidence_for`, `sub_node_of`, `co_node_of`, and `falsifies` `RCGConnector` edges into `RCGConnectorRegistry` (`[0_5_0_1]`) prior to reply.

## algorithm_and_logic

1. Extract and deduplicate `(inputs -> expected / expected_exc)` worked examples via `extract_worked_examples_for_board` (`[0_5_3_1_3]`) from `M3C` `IO_CASES`, `M1` `@rcg/input_analysis/data/*` nodes, and prior `WITNESS_TABLE_JSON:` reports.
2. Convert raw examples into typed `LeafWitness` records (`[0_5_3_1_0]`) and bind them with signature, preamble, `board_predicates`, `board_partial_terms`, and `@rcg/...` context into a `BranchHoleSpec` (`[0_5_3_1_1]`).
3. Enforce the `>= 2` worked-example dispatch gate and `WITNESS_TABLE_JSON:` SHA deduplication inside `MechanicalSolverBoard.dispatch_shared_solver_board` (`[0_5_3_1_4_0]`), running `CyclicCoordinator` over `eusolver`, `sypet`, `hoogle_plus`, and `frame_solver` (either in-process or via Cloud Tower `tower-submit`).
4. Lower exception sentinels via `lower_exception_sentinels_to_raises` (without unconditional Round-0 `atomic_line_normalizer` `_step_k` rewriting), verify candidates against `seed_witnesses` and `abundant_pool` with CEGIS counterexample feedback, score 7-axis certainty via `[0_5_0_3]`, persist board discoveries into `ActiveRCGCircuit`, and return `MechanicalLeafSolveResult` (`[0_5_3_1_2]`).
5. When probing boundary behavior or resolving candidate disagreements, invoke `MechanicalSolverBoard.emit_distinguishing_witness` (`[0_5_3_1_4_1]`) to generate distinguishing `(input -> output / exception)` witnesses, stamp them as `Rung 0` `@rcg/lab/witness/<node_id>/<sha>` nodes, and return strictly `@rcg/...` references.

## edge_cases_and_invariants

- **Strictly Zero-LLM Guarantee:** Every component in `[0_5_3_1]` executes with `m4_llm_calls == 0` and `m3_calls == 0`; neural generation is strictly forbidden.
- **Clean Round-0 Python (Retired `_step_k` Normalizer):** Unconditional Round-0 `atomic_line_normalizer` (`_step_k`) injection is retired; only `lower_exception_sentinels_to_raises` transforms synthesized ASTs so Round-0 Python remains idiomatic.
- **Dispatch & Deduplication Gates:** Synthesis never launches with fewer than `2` worked examples (`len(examples) < 2`), and identical witness table SHAs (`tried_witness_shas`) are skipped deterministically.
- **Write-Before-Send Reference Integrity:** All emitted witness and solver artifacts are committed to `ActiveRCGCircuit` (`[0_5_0_2]`) before any `@rcg/...` ref leaves the module.

## co_node_boundaries

- **Upstream Premises:** Target contracts, `M1` `@rcg/input_analysis/data/*` nodes, and `M3C` `IO_CASES` dereferenced via `[0_5_0_0]` and `[0_5_1_1]`; execution primitives from `code_runner` (`[0_5_3_0]`).
- **Co-Nodes:** Scores synthesized outcomes via `certainty` (`[0_5_0_3]`), records constraints in `ActiveRCGCircuit` (`[0_5_0_2]`) and `RCGConnectorRegistry` (`[0_5_0_1]`), and supplies proofs and witnesses to `blame_and_verdict` (`[0_5_3_2]`) and `belief_revision` (`[0_5_0_4]`).
- **Downstream Dependents:** Consumed by `m4_laboratory_verification` (`[0_5_4_3]`), supplying sacred `Rung 0` witness refs and negative constraints toward `M3B` (`[0_5_4_2_1]`).

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner
    name: code_runner
    contract: execute_behavioral_cases / run_structural_gates
    description: Supplies isolated deterministic execution helpers and runtime contracts.
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: stamp_rung0_observation / route_implicated_subnode_blame
    description: Consumes solver proofs and distinguishing Rung 0 witnesses for verdict and blame routing.
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: ActiveRCGCircuit.register_node / add_edge
    description: Persists sacred Rung 0 witnesses, CallableProfile, NegativeConstraint, and TreeTrimmingRecord nodes.
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
    name: certainty
    contract: evaluate_multi_axis_input_certainty
    description: Computes 7-axis certainty profiles and stepping-sine gains for solver outcomes.
sub_nodes:
  - LeafWitness
  - BranchHoleSpec
  - MechanicalLeafSolveResult
  - extract_worked_examples_for_board
  - MechanicalSolverBoard
```

Phase B target: `Research/pyramid_graph_model/laboratory/mechanical_solvers.py` (compat: `Research/pyramid_graph_model/leaf_solver_witness_bridge.py`, `Research/proto_graph_model/m4_lab_toolset.py`).
