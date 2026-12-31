---
id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.dispatch_shared_solver_board
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: dispatch_shared_solver_board
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_1_mechanical_solvers/node_0_5_3_1_4_MechanicalSolverBoard/node_0_5_3_1_4_0_dispatch_shared_solver_board/CORE_0_5_3_1_4_0_dispatch_shared_solver_board.md
super_node:
    name: MechanicalSolverBoard
    path: ../CORE_0_5_3_1_4_MechanicalSolverBoard.md
sub_nodes: []
---

# CORE 0_5_3_1_4_0 — dispatch_shared_solver_board

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalSolverBoard.dispatch_shared_solver_board
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [MechanicalSolverBoard](../CORE_0_5_3_1_4_MechanicalSolverBoard.md)

## sub_nodes

*(none yet)*

## definition

Enforces the `>= 2` witness threshold and `WITNESS_TABLE_JSON:` SHA deduplication, runs `CyclicCoordinator` over `SharedSolverBoard` across `eusolver`, `sypet`, `hoogle_plus`, and `frame_solver`, lowers exception sentinels cleanly without `_step_k` rewriting, commits board discoveries to `ActiveRCGCircuit`, and returns `MechanicalLeafSolveResult`.

## rcg_reads_and_writes

- **Reads:** Reads `BranchHoleSpec` (`[0_5_3_1_1]`), `seed_witnesses`, `abundant_pool`, `board_predicates`, `board_partial_terms`, `preamble_code`, and `self.tried_witness_shas` (`m4_llm_calls == 0`, `m3_calls == 0`).
- **Writes:** Commits `CallableProfile` (`co::prof::<fn>::<idx>`), `NegativeConstraint` (`co::neg::<fn>::<cid>` with `falsifies` edge), `TreeTrimmingRecord` (`co::trim::<fn>::<solver>_<cycle>`), `PartialSubNode` (`sub::<fn>::<tid>` with `sub_node_of` edge), `Rung 0` witness refs (`@rcg/lab/witness/<node_id>/<sha>`), and `verified_body` onto `self.circuit` (`[0_5_0_2]`) prior to reply.

## algorithm_and_logic

1. **Dispatch & SHA Deduplication Gates:**
   - Check `len(hole_spec.seed_witnesses) >= 2`; if `< 2`, return an unsolved `MechanicalLeafSolveResult` immediately (`solved=False`, `cegis_rounds=0`, `m4_llm_calls=0`) without launching `CyclicCoordinator`.
   - Format `report_str = format_structured_witness_report(hole_spec.fn_name, hole_spec.seed_witnesses)` and compute `witness_sha = hashlib.sha256(report_str.encode("utf-8")).hexdigest()[:16]` over `WITNESS_TABLE_JSON:` + `hole_spec.hole_id`. If `witness_sha in self.tried_witness_shas`, return early to prevent redundant solver churn; otherwise record `witness_sha` in `self.tried_witness_shas`.
2. **Board Initialization:** Build `extra_ns = _build_preamble_namespace(hole_spec.preamble_code)` and instantiate `SharedSolverBoard(fn_name, param_names, signature, one_hop_context, extra_namespace=extra_ns)`. Seed `[w.to_shared_board_row() for w in hole_spec.seed_witnesses]` (`origin="spec_seed"`, `cycle=0`), export `hole_spec.board_predicates` and `hole_spec.board_partial_terms`, and encode `board_pool_rows = [w.to_shared_board_row() for w in hole_spec.abundant_pool]`.
3. **CEGIS Loop (`1..max_cegis_rounds`, default `4`, within `timeout_s=30.0`):**
   - Check remaining budget `rem = timeout_s - (time.monotonic() - t0)`; abort loop if `rem <= 0.5`.
   - Run `CyclicCoordinator(solver_order=order, max_cycles=2, total_timeout_s=max(2.0, rem), per_step_timeout_s=min(24.0, max(1.5, rem * 0.55)))` across `solver_order` defaulting to `("eusolver", "sypet", "hoogle_plus", "frame_solver")` (in-process or via Cloud Tower `tower-submit` when `self.use_tower=True`).
   - Concatenate `hole_spec.preamble_code` (if non-empty) with `candidate_raw` and apply `lowered_code = lower_exception_sentinels_to_raises(combined_src)`. Do NOT apply unconditional Round-0 `atomic_line_normalizer` (`_step_k`) rewriting.
   - Verify `lowered_code` via `verify_code_on_witness_pool` on both `hole_spec.seed_witnesses` and `hole_spec.abundant_pool`.
   - If `seed_chk["all_passed"] and pool_chk["all_passed"]`, set `solved = True` and break; otherwise add up to `4` failing counterexamples (`pool_chk["counterexamples"][:4] or seed_chk["counterexamples"][:4]`) via `board.add_examples(..., origin="cegis_cex", cycle=cegis_round)` and call `board.refresh_partial_masks()`.
4. **Certainty & Write-Before-Send Circuit Commit:**
   - Score 7-axis certainty via `evaluate_multi_axis_input_certainty("solver_proven_solution" if solved else "lab_counterexample", source_node_id=target_node_id, focal_node_id=node_id or hole_spec.super_node_id, circuit=self.circuit, passed_checks=pool_passed, total_checks=pool_total, verified_rung0=solved, solver_refuted=not solved, is_solver_proven=solved, statement_text=lowered_code or raw_solver_code, pool_size=pool_total, boundary_categories_covered=hole_spec.boundary_categories if solved else 1, is_exhaustive_proof=solved)` (`[0_5_0_3]`).
   - Commit board artifacts (`CallableProfile`, `NegativeConstraint`, `TreeTrimmingRecord`, partial terms) and, when `solved` and `node_id` is present on `self.circuit.headers`, set `hdr.verified_body = lowered_code` and `hdr.metadata["solver_proven_solution"] = True`. Commit witness refs (`witness_rcg_refs`) into `self.circuit` before returning `MechanicalLeafSolveResult` (`[0_5_3_1_2]`).

## edge_cases_and_invariants

- **Retired `_step_k` Rewriter:** Unconditional Round-0 `atomic_line_normalizer` (`_step_k`) injection MUST NEVER run inside `dispatch_shared_solver_board`; only `lower_exception_sentinels_to_raises` executes.
- **Disallowed Sentinel Guard:** If `lower_exception_sentinels_to_raises` encounters an invalid identifier or disallowed exception sentinel, treat the candidate as failing verification and continue to the next CEGIS round/solver rather than crashing.
- **Strict Counterexample Cap:** At most `4` CEGIS counterexamples per round are injected onto `SharedSolverBoard` to prevent board bloat.
- **Zero-LLM Invariant:** `m4_llm_calls == 0` and `m3_calls == 0` under all paths.

## co_node_boundaries

- **Upstream Premises:** Consumes `BranchHoleSpec` (`[0_5_3_1_1]`) constructed from `extract_worked_examples_for_board` (`[0_5_3_1_3]`).
- **Co-Nodes:** Invokes `evaluate_multi_axis_input_certainty` (`[0_5_0_3]`) and commits artifacts into `ActiveRCGCircuit` (`[0_5_0_2]`).
- **Downstream Dependents:** Returns `MechanicalLeafSolveResult` (`[0_5_3_1_2]`) to `m4_laboratory_verification` (`[0_5_4_3]`) and `blame_and_verdict` (`[0_5_3_2]`).

## design

```yaml
inputs:
  - name: self
    type: MechanicalSolverBoard
    description: "MechanicalSolverBoard coordinator instance."
  - name: hole_spec
    type: BranchHoleSpec
    description: "Typed synthesis hole specification with >= 2 seed witnesses and abundant pool."
  - name: node_id
    type: str
    default: "\"\""
    kw_only: true
    description: "Target @rcg/... node ID in ActiveRCGCircuit receiving verified_body and board artifacts."
  - name: solver_order
    type: Optional[Sequence[str]]
    default: "None"
    kw_only: true
    description: "Optional override for cyclic solver sequence; defaults to (\"eusolver\", \"sypet\", \"hoogle_plus\", \"frame_solver\")."
  - name: max_cegis_rounds
    type: int
    default: "4"
    kw_only: true
    description: "Maximum CEGIS counterexample refinement rounds."
  - name: timeout_s
    type: float
    default: "30.0"
    kw_only: true
    description: "Total wall-clock timeout budget in seconds."
outputs:
  name: solve_result
  type: MechanicalLeafSolveResult
  description: "Complete zero-LLM provenance, clean lowered_code, certainty profile, and committed witness_rcg_refs."
raises:
  - type: ValueError
    description: "Raised only if hole_spec.fn_name is empty or preamble_code fails AST compilation."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.BranchHoleSpec
    name: BranchHoleSpec
    contract: "Supplies seed_witnesses, abundant_pool, predicates, partial terms, and preamble."
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers.MechanicalLeafSolveResult
    name: MechanicalLeafSolveResult
    contract: "Return record type populated by dispatch_shared_solver_board."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Receives CallableProfile, NegativeConstraint, TreeTrimmingRecord, and verified_body prior to reply."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
    name: certainty
    contract: "Computes 7-axis MultiAxisInputCertainty for solved or counterexample outcome."
```

Phase B target: `Research/pyramid_graph_model/laboratory/mechanical_solvers.py` (`MechanicalSolverBoard.dispatch_shared_solver_board`; compat `Research/pyramid_graph_model/leaf_solver_witness_bridge.py::solve_leaf_or_branch_with_mechanical_board`, `Research/proto_graph_model/m4_lab_toolset.py::run_shared_board_in_process`).
