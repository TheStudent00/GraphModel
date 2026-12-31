---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.revise_stratified_beliefs
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: revise_stratified_beliefs
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_4_belief_revision/node_0_5_0_4_3_revise_stratified_beliefs/CORE_0_5_0_4_3_revise_stratified_beliefs.md
super_node:
    name: belief_revision
    path: ../CORE_0_5_0_4_belief_revision.md
sub_nodes: []
---

# CORE 0_5_0_4_3 — revise_stratified_beliefs

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.revise_stratified_beliefs
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [belief_revision](../CORE_0_5_0_4_belief_revision.md)

## sub_nodes

*(none — leaf node)*

## definition

Zero-LLM `StratifiedMaxSAT` belief revision engine combining `solve_with_stratified_assumptions`, `_extract_minimal_unsat_core`, `relax_rung2_structural_box`, `escalate_rung1_premise_reevaluation`, and `ActiveRCGCircuit.apply_maxsat_revision`. Hard-pins sacred `Rung 0` empirical witnesses (`DIRECT=1.00`, `sacred=True` or `certainty >= 0.95`), keeps advisory `M3A` diagnoses strictly isolated at `DIRECT=0.30`, peels `Rung 3 -> Rung 2 -> Rung 1` contradictions via Z3 `Optimize`, extracts minimal `unsat_core` explanations, and writes retractions + `mismatch_tension` + CoW differentiation back into `ActiveRCGCircuit`.

## rcg_reads_and_writes

- **Reads:** Sequence of `BeliefAtom` constraints grounded in `M4` Laboratory verdicts (`[0_5_3_2]`), `certainty` weights (`[0_5_0_3]`), and `ActiveRCGCircuit.headers`.
- **Writes:** Mutates retracted non-sacred `WarmHeader` entries in `ActiveRCGCircuit` (`status="falsified"`, `mismatch_tension = min(1.0, mismatch_tension + 0.50)`, triggers `maybe_differentiate` -> `private_adapter::<node_id>` when `>= 0.65`) and returns `MaxSATRevisionResult` + `circuit_revision` summary.

## algorithm_and_branching

1. **Lazy Z3 Import:** Import `z3` inside function scope so static host imports never require local Z3 (enabling remote `tower-submit` execution).
2. **Partition Hard vs. Soft:** Split `beliefs` into `hard_beliefs = [b for b in beliefs if b.is_hard]` and `soft_beliefs = [b for b in beliefs if not b.is_hard]`.
3. **Hard Rung-0 Consistency Gate:** Solve `background_constraints + hard_beliefs` in `z3.Solver()`. If `!= z3.sat`, extract minimal `hard_unsat_core` via `_extract_minimal_unsat_core` (`solver.set(unsat_core=True)`, `assert_and_track(formula, Bool(f"__track__{bid}"))`) and return `MaxSATRevisionResult(hard_consistent=False, hard_unsat_core=hard_core)`.
4. **Continuous Weighted MaxSAT:** Build `z3.Optimize()`, assert hard/background constraints, and for each `sb` in `soft_beliefs`, compute `w = continuous_stiffness_weight(sb.certainty)`, create `ind = z3.Bool(f"__keep__{sb.belief_id}")`, add `z3.Implies(ind, sb.formula)`, and `opt.add_soft(ind, weight=w, id="certainty_continuum")`. Evaluate `opt.model()` to partition `surviving_ids` vs. `retracted_ids` and `retracted_node_ids`.
5. **Minimal Unsat-Core Explanations & Stratified Escalation:** For each `rbid` in `retracted_ids`, extract minimal `unsat_core` against `surviving_pairs`. Provide `relax_rung2_structural_box(relax_factor=0.75)` (dampening `rung_band > 1` certainties to `max(0.05, round(u * 0.75, 6))`) and `escalate_rung1_premise_reevaluation` (flagging `rung_band == 1` beliefs implicated in unsat cores).
6. **Circuit Write-Back:** Call `circuit.apply_maxsat_revision(rev)` skipping `hdr is None or hdr.is_sacred_rung0`, marking `status="falsified"`, adding `+0.50` `mismatch_tension`, and calling `maybe_differentiate(nid)`.

## edge_cases_and_invariants

- **Rung-0 Immutability:** Both `solve_with_stratified_assumptions` (`is_hard`) and `apply_maxsat_revision` (`hdr.is_sacred_rung0`) guard against retracting or falsifying sacred `Rung 0` empirical witnesses.
- **Host-Side Zero-Z3 Safety:** Lazy `import z3` permits host planning/tests to import the module cleanly while running Z3 inside Cloud Tower.
- **Unsat Optimizer Guard:** If `opt.check() != z3.sat`, returns `MaxSATRevisionResult(hard_consistent=False, stiffness_weights=weights)` cleanly.

## design

```yaml
decorator: null
inputs:
  - name: beliefs
    type: Sequence[BeliefAtom]
  - name: background_constraints
    type: Sequence[Any]
    default: ()
  - name: circuit
    type: Optional[ActiveRCGCircuit]
    default: null
  - name: alpha
    type: float
    default: 0.65
  - name: num_rungs
    type: int
    default: 4
outputs:
  - name: revision_result
    type: MaxSATRevisionResult
  - name: circuit_revision
    type: Dict[str, Any]
raises:
  - type: ImportError
    description: z3-solver is unavailable in the local Python environment outside Cloud Tower
co_nodes:
  - BeliefAtom
  - MaxSATRevisionResult
  - continuous_stiffness_weight
  - archive_falsified_node
sub_nodes: []
```

**Python Signatures:**
```python
def revise_stratified_beliefs(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
    circuit: Optional[ActiveRCGCircuit] = None,
    alpha: float = 0.65,
    num_rungs: int = 4,
) -> Tuple[MaxSATRevisionResult, Dict[str, Any]]:
def solve_with_stratified_assumptions(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
    alpha: float = 0.65,
    num_rungs: int = 4,
) -> MaxSATRevisionResult:
def relax_rung2_structural_box(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
    relax_factor: float = 0.75,
) -> MaxSATRevisionResult:
def escalate_rung1_premise_reevaluation(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
) -> Dict[str, Any]:
```

Phase B target: `Research/pyramid_graph_model/rcg/belief_revision.py` (compat: `Research/proto_graph_model/stratified_maxsat.py` & `active_rcg_circuit.py`).
