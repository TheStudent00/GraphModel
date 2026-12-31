---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalLeafSolveResult
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: MechanicalLeafSolveResult
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_1_mechanical_solvers/node_0_5_3_1_2_MechanicalLeafSolveResult/CORE_0_5_3_1_2_MechanicalLeafSolveResult.md
super_node:
    name: mechanical_solvers
    path: ../CORE_0_5_3_1_mechanical_solvers.md
sub_nodes: []
---

# CORE 0_5_3_1_2 — MechanicalLeafSolveResult

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalLeafSolveResult
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [mechanical_solvers](../CORE_0_5_3_1_mechanical_solvers.md)

## sub_nodes

*(none yet)*

## definition

Complete zero-LLM synthesis provenance, clean lowered Python output, CEGIS round telemetry, and 7-axis certainty record (`@dataclass`) returned by `MechanicalSolverBoard.dispatch_shared_solver_board`.

## rcg_reads_and_writes

- **Reads:** Aggregates `MultiAxisInputCertainty` (`[0_5_0_3]`), `SharedSolverBoard.handoff_ledger` counts, `CyclicCoordinator` `tree_trimming_history`, and committed `@rcg/lab/witness/<node_id>/<sha>` URIs (`witness_rcg_refs`).
- **Writes:** Supplies immutable-style verification provenance and `witness_rcg_refs` consumed by `blame_and_verdict` (`[0_5_3_2]`) and `m4_laboratory_verification` (`[0_5_4_3]`) under strict `m4_llm_calls == 0` accounting.

## algorithm_and_logic

1. **Dataclass Fields:** Captures `solved: bool`, `fn_name: str`, `winning_solver: str`, `raw_solver_code: str`, `lowered_code: str`, `seed_passed: int`, `seed_total: int`, `pool_passed: int`, `pool_total: int`, `cegis_rounds: int`, `elapsed_s: float`, `certainty: MultiAxisInputCertainty`, `structured_witness_report: str`, `handoff_events_count: int`, `tree_trimming_history: List[Dict[str, Any]]`, `witness_rcg_refs: List[str]`, `m3_calls: int = 0`, and `m4_llm_calls: int = 0` (using defaults at the tail or `field(default=...)` ordering so Python dataclass construction stays valid).
2. **Retirement of Unconditional Round-0 `atomic_line_normalizer` (`_step_k`):** Stores `lowered_code` produced solely by `lower_exception_sentinels_to_raises(combined_src)` — converting `return '__RCG_RAISE__:ExcName:tag'` and conditional `ast.IfExp` sentinel branches into clean Python `raise ExcName(...)` statements — without running unconditional Round-0 `atomic_line_normalizer` (`_step_k`) rewriting, keeping Round-0 Python idiomatic and readable.
3. **Zero-LLM & Zero-M3 Provenance Accounting:** Records `m3_calls == 0` and `m4_llm_calls == 0` alongside `winning_solver`, `cegis_rounds`, `handoff_events_count`, and `tree_trimming_history` so downstream `M4` / `M5` audits verify deterministic mechanical synthesis without neural calls.
4. **Reference-Only Witness Linkage:** Carries `witness_rcg_refs: List[str]` pointing strictly to `@rcg/lab/witness/<node_id>/<sha>` nodes already persisted in `ActiveRCGCircuit` (`[0_5_0_2]`) via Write-Before-Send.

## edge_cases_and_invariants

- **Clean Code Invariant:** `lowered_code` MUST NEVER contain synthesized `_step_k` temporaries injected unconditionally at Round 0, and MUST parse cleanly via `ast.parse` with zero remaining `__RCG_RAISE__:` return sentinels when `solved is True`.
- **Dual-Pool Parity:** `solved is True` holds if and only if both `seed_passed == seed_total` and `pool_passed == pool_total` (`seed_total > 0` and `pool_total > 0`).
- **Zero-LLM Invariant:** `m4_llm_calls == 0` and `m3_calls == 0` MUST hold on every instance returned by `[0_5_3_1_4_0]`.

## co_node_boundaries

- **Upstream Premises:** Constructed by `MechanicalSolverBoard.dispatch_shared_solver_board` (`[0_5_3_1_4_0]`) using `MultiAxisInputCertainty` (`[0_5_0_3]`).
- **Co-Nodes:** Companion record to `BranchHoleSpec` (`[0_5_3_1_1]`) and `LeafWitness` (`[0_5_3_1_0]`).
- **Downstream Dependents:** Consumed by `blame_and_verdict` (`[0_5_3_2]`) for `Rung 0` stamping and by `m4_laboratory_verification` (`[0_5_4_3]`).

## design

```yaml
decorator: dataclass
inputs:
  - name: solved
    type: bool
    description: "True iff candidate passed 100% of seed_witnesses and abundant_pool."
  - name: fn_name
    type: str
    description: "Target callable name."
  - name: winning_solver
    type: str
    description: "Name of the mechanical solver that produced the winning candidate."
  - name: raw_solver_code
    type: str
    description: "Unlowered Python code emitted by CyclicCoordinator."
  - name: lowered_code
    type: str
    description: "Clean Python code after lower_exception_sentinels_to_raises with zero Round-0 _step_k injection."
  - name: seed_passed
    type: int
    description: "Count of passing seed_witnesses."
  - name: seed_total
    type: int
    description: "Total count of seed_witnesses."
  - name: pool_passed
    type: int
    description: "Count of passing abundant_pool witnesses."
  - name: pool_total
    type: int
    description: "Total count of abundant_pool witnesses."
  - name: cegis_rounds
    type: int
    description: "Number of CEGIS counterexample rounds executed."
  - name: elapsed_s
    type: float
    description: "Wall-clock duration in seconds."
  - name: certainty
    type: MultiAxisInputCertainty
    description: "7-axis mechanical certainty profile from [0_5_0_3]."
  - name: structured_witness_report
    type: str
    description: "Formatted expected_io + assert + WITNESS_TABLE_JSON report."
  - name: handoff_events_count
    type: int
    description: "Number of cross-solver handoff events recorded on SharedSolverBoard."
  - name: tree_trimming_history
    type: List[Dict[str, Any]]
    description: "Per-solver tree-trimming and refutation telemetry records."
  - name: witness_rcg_refs
    type: List[str]
    description: "Committed @rcg/lab/witness/... URIs persisted in ActiveRCGCircuit."
  - name: m3_calls
    type: int
    default: "0"
    description: "Neural M3 call count (always 0)."
  - name: m4_llm_calls
    type: int
    default: "0"
    description: "M4 LLM call count (always 0)."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
    name: certainty
    contract: "Provides MultiAxisInputCertainty dataclass for the certainty field."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.dispatch_shared_solver_board
    name: dispatch_shared_solver_board
    contract: "Constructs and returns MechanicalLeafSolveResult."
```

Phase B target: `Research/pyramid_graph_model/laboratory/mechanical_solvers.py` (`MechanicalLeafSolveResult`; compat `Research/pyramid_graph_model/leaf_solver_witness_bridge.py`).
