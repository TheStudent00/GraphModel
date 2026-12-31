---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: blame_and_verdict
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_2_blame_and_verdict/CORE_0_5_3_2_blame_and_verdict.md
super_node:
    name: laboratory
    path: ../CORE_0_5_3_laboratory.md
sub_nodes:
    - name: LabVerdict
      path: node_0_5_3_2_0_LabVerdict/CORE_0_5_3_2_0_LabVerdict.md
    - name: exclude_exception_class_symbols
      path: node_0_5_3_2_1_exclude_exception_class_symbols/CORE_0_5_3_2_1_exclude_exception_class_symbols.md
    - name: classify_structural_vs_behavioral_tier
      path: node_0_5_3_2_2_classify_structural_vs_behavioral_tier/CORE_0_5_3_2_2_classify_structural_vs_behavioral_tier.md
    - name: localize_failing_symbols
      path: node_0_5_3_2_3_localize_failing_symbols/CORE_0_5_3_2_3_localize_failing_symbols.md
    - name: VerdictAndBlameRouter
      path: node_0_5_3_2_4_VerdictAndBlameRouter/CORE_0_5_3_2_4_VerdictAndBlameRouter.md
---

# CORE 0_5_3_2 — blame_and_verdict

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [laboratory](../CORE_0_5_3_laboratory.md)

## sub_nodes

- [LabVerdict](node_0_5_3_2_0_LabVerdict/CORE_0_5_3_2_0_LabVerdict.md) — Pure zero-LLM empirical verdict `@dataclass` (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) capturing `M4` Laboratory verification outcomes without mutating `M3A`, `M3B`, or global `Reflective Call Graph` (`RCG`) state directly.
- [exclude_exception_class_symbols](node_0_5_3_2_1_exclude_exception_class_symbols/CORE_0_5_3_2_1_exclude_exception_class_symbols.md) — Zero-LLM AST, base-class, and naming-convention classifier (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) mirroring `_is_exception_class_symbol` from `m4_lab_toolset.py`.
- [classify_structural_vs_behavioral_tier](node_0_5_3_2_2_classify_structural_vs_behavioral_tier/CORE_0_5_3_2_2_classify_structural_vs_behavioral_tier.md) — Anti-rubber-stamp zero-LLM tier classifier (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) that separates empirical behavioral proof from syntax/AST/arity structural passes (`STRUCTURAL_OOP_PASS`) and exception-class fast checks.
- [localize_failing_symbols](node_0_5_3_2_3_localize_failing_symbols/CORE_0_5_3_2_3_localize_failing_symbols.md) — Five-tier upstream-first zero-LLM fault localizer (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`; compat `m4_lab_toolset.localize_failing_symbols` + `per_node_lab_verifier.select_repair_target_respecting_shield`).
- [VerdictAndBlameRouter](node_0_5_3_2_4_VerdictAndBlameRouter/CORE_0_5_3_2_4_VerdictAndBlameRouter.md) — Active `Reflective Call Graph` (`RCG`) verdict committer and typed connector blame router (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) implementing strict Write-Before-Send into `[0_5_0]` (`TwoRCGBridge`, `ActiveRCGCircuit`, and `RCGConnectorRegistry`) and returning strictly `@rcg/...` references validated by `assert_reference_only_envelope` (`[0_5_1_1]`).

## definition

Zero-LLM empirical verdict classifier, sacred `Rung 0` stamper, upstream-first fault localizer, and typed `RCGConnector` blame router (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`; compat `per_node_lab_verifier.py` + `general_lab_verifier.py` + `m4_lab_toolset.py`). Guarantees `m4_llm_calls == 0`, prevents exception classes from distorting behavioral verification queues, blocks structural-only checks from claiming behavioral certainty (`< 0.70` vs. `>= 0.92`), shields already-verified nodes from destructive rewrites, stamps sacred `Rung 0` observations (`DIRECT=1.00`), and routes `blames_sub_node` and `CONFLICT_FLAGGED_M3B_VS_M3C` edges directly into the Central Active `Reflective Call Graph` (`[0_5_0]`) via Write-Before-Send.

## rcg_reads_and_writes

- **Reads:** Dereferences candidate code artifacts, `M3C` `IO_CASES`, `M1` `@rcg/input_analysis/data/*` worked examples, execution tracebacks from `code_runner` (`[0_5_3_0]`), and solver witnesses from `mechanical_solvers` (`[0_5_3_1]`) via `TwoRCGBridge` (`[0_5_0_0]`). Reads prior node verification outcomes and `WarmHeader` certainty values from `ActiveRCGCircuit` (`[0_5_0_2]`).
- **Writes:** Commits sacred `Rung 0` empirical observation nodes (`@rcg/lab/observation/<node_id>/r<round_idx>`), `ProposeGlobalUpdate` proposals (`@rcg/lab/proposal/<node_id>/r<round_idx>`), blame counterexample nodes (`@rcg/lab/blame/<super_id>/<sub_id>`), conflict nodes (`@rcg/lab/conflict/<node_id>/<idx>`), and typed `blames_sub_node`, `depends_on`, and `conflicts_with` `RCGConnector` edges into `RCGConnectorRegistry` (`[0_5_0_1]`) and `ActiveRCGCircuit` (`[0_5_0_2]`) before emitting any `RCGReferenceEnvelope`.

## algorithm_and_logic

1. Filter candidate symbol sets through `exclude_exception_class_symbols` (`[0_5_3_2_1]`) so pure exception definitions are routed to structural exception validation and excluded from behavioral repair queues and `StratifiedMaxSAT` retraction sets.
2. Receive execution counts, solver proofs, and raw `certainty_u` from `code_runner` (`[0_5_3_0]`) and `mechanical_solvers` (`[0_5_3_1]`), then classify the outcome via `classify_structural_vs_behavioral_tier` (`[0_5_3_2_2]`) into `behavioral_proven`, `structural_only`, `behavioral_failed`, or `exception_structural_pass`.
3. Stamp the `Rung 0` observation (`DIRECT=1.00`), stepping-sine continuum score (`[0_5_0_3]`), `belief_revision` outcome (`[0_5_0_4]`), and `ProposeGlobalUpdate` artifact via `VerdictAndBlameRouter.stamp_rung0_observation` (`[0_5_3_2_4_0]`).
4. When verification fails, run `localize_failing_symbols` (`[0_5_3_2_3]`) with verified-node shielding and invoke `VerdictAndBlameRouter.route_implicated_subnode_blame` (`[0_5_3_2_4_1]`) to persist `blames_sub_node` and `CONFLICT_FLAGGED_M3B_VS_M3C` artifacts in `[0_5_0]`.
5. Package the immutable `LabVerdict` (`[0_5_3_2_0]`) carrying `verdict_rcg_ref` and a validated `RCGReferenceEnvelope` (`[0_5_1_1]`) for return to `laboratory_liaison` (`[0_5_4_1_2]`).

## edge_cases_and_invariants

- **Strict Zero-LLM Guarantee:** Every class, function, and method in this module MUST maintain `m4_llm_calls == 0` with zero neural generation or batch inference calls.
- **Anti-Rubber-Stamp Certainty Ceiling:** Syntax/AST/arity structural passes (`STRUCTURAL_OOP_PASS`) MUST carry `structural_only=True` and `certainty_u` strictly `< 0.70` (`[0.45, 0.65]`), never `>= 0.85`.
- **Write-Before-Send & Reference-Only Dispatch:** Every outbound `RCGReferenceEnvelope` MUST contain strictly `@rcg/...` references already committed to `[0_5_0]`, validated by `assert_reference_only_envelope` (`[0_5_1_1]`).
- **Conflict & Shield Preservation:** Verified-shielded nodes are never targeted for destructive rewrite, and non-crashing `M3B`-vs-`M3C` value mismatches are preserved as `CONFLICT_FLAGGED_M3B_VS_M3C` nodes rather than silently dropped.

## co_node_boundaries

- **Upstream Premises:** Execution traces and structural gate results from `code_runner` (`[0_5_3_0]`); solver proofs and distinguishing witnesses from `mechanical_solvers` (`[0_5_3_1]`).
- **Co-Nodes:** Synchronizes with `TwoRCGBridge` (`[0_5_0_0]`), `RCGConnectorRegistry` (`[0_5_0_1]`), `ActiveRCGCircuit` (`[0_5_0_2]`), `certainty` (`[0_5_0_3]`), `belief_revision` (`[0_5_0_4]`), and `assert_reference_only_envelope` (`[0_5_1_1]`).
- **Downstream Dependents:** Consumed by `m4_laboratory_verification` (`[0_5_4_3]`) and dispatched via `laboratory_liaison` (`[0_5_4_1_2]`) to `M2`, `M3B`, and `M5`.

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner
    name: code_runner
    contract: execute_behavioral_cases / run_structural_gates / capture_execution_traceback
    description: Supplies deterministic test counts, structural gate statuses, and execution tracebacks.
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.mechanical_solvers
    name: mechanical_solvers
    contract: dispatch_shared_solver_board / emit_distinguishing_witness
    description: Supplies zero-LLM solver proofs and distinguishing Rung 0 witnesses.
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
    name: belief_revision
    contract: revise_stratified_beliefs / record_m3b_vs_m3c_conflict
    description: Executes StratifiedMaxSAT belief revision on empirical refutation and preserves conflicts.
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation
    name: dereference_and_validation
    contract: assert_reference_only_envelope
    description: Validates strict reference-only @rcg/... outbound envelopes before return to M2.
sub_nodes:
  - LabVerdict
  - exclude_exception_class_symbols
  - classify_structural_vs_behavioral_tier
  - localize_failing_symbols
  - VerdictAndBlameRouter
```

Phase B target: `Research/pyramid_graph_model/laboratory/blame_and_verdict.py` (compat: `Research/pyramid_graph_model/per_node_lab_verifier.py`, `Research/pyramid_graph_model/general_lab_verifier.py`, `Research/proto_graph_model/m4_lab_toolset.py`).
