---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule.verify_node_bottom_up
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: verify_node_bottom_up
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_3_m4_laboratory_verification/node_0_5_4_3_0_M4LaboratoryVerificationModule/node_0_5_4_3_0_0_verify_node_bottom_up/CORE_0_5_4_3_0_0_verify_node_bottom_up.md
super_node:
    name: M4LaboratoryVerificationModule
    path: ../CORE_0_5_4_3_0_M4LaboratoryVerificationModule.md
sub_nodes: []
---

# CORE 0_5_4_3_0_0 — verify_node_bottom_up

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m4_laboratory_verification.M4LaboratoryVerificationModule.verify_node_bottom_up
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [M4LaboratoryVerificationModule](../CORE_0_5_4_3_0_M4LaboratoryVerificationModule.md)

## sub_nodes

*(none yet)*

## definition

Strictly zero-LLM (`m4_llm_calls == 0`) bottom-up per-node verification driver: dereferences an incoming `laboratory_liaison` `RCGReferenceEnvelope`, executes `code_runner` (`[0_5_3_0]`), probes `mechanical_solvers` (`[0_5_3_1]`), applies `blame_and_verdict` (`[0_5_3_2]`: sacred `Rung 0` stamping, `structural-only` `<0.70` certainty cap for untested helpers, `blames_sub_node` edges), invokes `belief_revision` (`[0_5_0_4]`: `StratifiedMaxSAT` plus falsification archiving and honest `CONFLICT_FLAGGED_M3B_VS_M3C` preservation), and returns strictly verdict/blame `@rcg/...` references via `RCGReferenceEnvelope`.

## signature_and_data_shapes

```python
def verify_node_bottom_up(
    self,
    envelope: RCGReferenceEnvelope,
    *,
    bridge: TwoRCGBridge,
    m4_lab_toolset: Any,
    round_idx: int = 0,
    leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
    verified_shield: bool = False,
) -> RCGReferenceEnvelope: ...
```

- **Inbound `envelope`:** Validated `RCGReferenceEnvelope` (`relation="submits_for_verification"`, `intent="verify_node"`) carrying candidate node ref `@rcg/code/node/<id>`, `M3C` suite ref `@rcg/tests/<slug>`, assembled dependency refs, and `@rcg/input_analysis/data/*` refs.
- **Constructed `LabVerdict` & `ProposeGlobalUpdate`:** Records `passed`, `certainty_u` (`1.0` for mechanical proof, `>=0.92` for behavioral pass, `<0.70` for `structural_only`, `<=0.45` on failure), `callable_profiles`, `negative_constraints`, `belief_revision`, `conflict_reports`, and `m4_llm_calls=0`.
- **Outbound `RCGReferenceEnvelope`:** References persisted `@rcg/lab/observation/<id>/r<round_idx>`, `@rcg/lab/proposal/<id>/r<round_idx>`, and any `@rcg/lab/blame/*` or `@rcg/lab/conflict/*` nodes.

## rcg_reads_and_writes

- **Reads:** Calls `assert_reference_only_envelope(envelope, bridge=bridge)` and `bridge.dereference_rcg_refs` (`O(1)`) to load candidate isolated code, verified dependency code, `M3C` `IO_CASES`, `@rcg/input_analysis/data/*` worked examples, `1`-hop `co-node` contracts, and `ActiveRCGCircuit` prior `WarmHeader` certainty.
- **Writes:** Commits sacred `Rung 0` (`DIRECT=1.00`) observations, `StratifiedMaxSAT` belief revision records + falsification archives (`[0_5_0_4]`), `CONFLICT_FLAGGED_M3B_VS_M3C` nodes/edges when non-crashing `M3B`-vs-`M3C` mismatches occur, `blames_sub_node` connector edges (`[0_5_0_1]`), and `ProposeGlobalUpdate` proposals (`@rcg/lab/proposal/...`) into `[0_5_0]` prior to emitting the outbound `RCGReferenceEnvelope`.

## algorithm_and_branching

1. Validate inbound `envelope` and dereference candidate code, dependencies, `M3C` `IO_CASES`, and `M1` worked examples via `TwoRCGBridge.dereference_rcg_refs`; if `verified_shield` holds, immediately stamp `LAB_PASS` ref and return.
2. **Single-Source Dependency Resolution & AST Top-Level Deduplication:** Load assembled dependency code strictly from `@rcg/code/deps/*` refs when present (falling back to `target_rec["assembled_deps_code"]` only when zero `@rcg/code/deps/*` refs exist — never appending both!), deduplicate all dependency chunks by exact trimmed source AND AST top-level symbol names (`FunctionDef`, `AsyncFunctionDef`, `ClassDef`), and strip any dependency definition whose symbol duplicates an earlier chunk or the candidate node's own top-level symbol before assembling `eval_code`.
3. **Verbatim Round-0 Verification (Zero Retired `normalize_to_atomic_lines`):** Verify candidate `isolated_code` verbatim without calling the retired Round-0 mechanical `normalize_to_atomic_lines` rewriter (apply `ast.unparse` compaction only if `isolated_code` exceeds `max_isolated_lines`, and raise `ValueError` above `max_isolated_lines + 15`); hoist `from __future__` imports across dependency + candidate code, compute `forbidden_upstream` and `oop_self_scope`, and run deterministic structural gates via `code_runner` (`ast.parse`, `_collect_unbound_names`, `run_oop_safety_gate`, `_check_composer_ast_delegation`).
4. Execute behavioral checks (`IO_CASES`, worked examples, or structural exception/class probe) inside `m4_lab_toolset.evaluate_and_enrich`, extracting `WITNESS_TABLE_JSON` witnesses, `callable_profiles`, and `negative_constraints`.
5. Run `classify_structural_vs_behavioral_tier` (`[0_5_3_2_2]`): block syntax-only/structural-only passes from `>=0.85` behavioral certainty by clamping `structural_only=True` outcomes strictly `<0.70`.
6. Compute `stepping_certainty_continuum` (`[0_5_0_3]`) and invoke `belief_revision` (`[0_5_0_4]`, `StratifiedMaxSAT` via `z3` when present or continuum stiffness fallback) plus falsification archiving.
7. When failing on a witness-backed leaf (`len(parsed_w) >= 2`, zero prior try on that witness SHA) and `enable_mechanical_leaf_solver=True`, invoke `mechanical_solvers` (`[0_5_3_1]`: 5-solver board) and re-verify any normalized candidate (`<= max_isolated_lines`, zero nested calls).
8. Detect non-crashing `M3B`-vs-`M3C` value mismatches (`is_non_crashing_value_mismatch`) via `build_conflict_reports` and preserve them as `CONFLICT_FLAGGED_M3B_VS_M3C` nodes/edges; run `VerdictAndBlameRouter` (`[0_5_3_2_4]`) to emit `blames_sub_node` edges for implicated `sub_node`s; commit all `@rcg/lab/*` artifacts to `[0_5_0]` and return the validated `RCGReferenceEnvelope`.

## edge_cases_and_invariants

- **Hard `m4_llm_calls == 0` Invariant:** Never calls any LLM backend; if `M3C` tests are missing, relies strictly on `structural-only` `<0.70` gating or worked examples rather than synthesizing tests inside `M4`.
- **Single-Source Dependency Deduplication:** Even if an inbound envelope carries both legacy `assembled_deps_code` and `@rcg/code/deps/*` refs (or overlapping sibling code refs), AST top-level symbol deduplication guarantees zero synthetic `Duplicate top-level definition` failures in `run_oop_safety_gate`.
- **Zero Retired Round-0 Normalization:** `verify_node_bottom_up` NEVER invokes `normalize_to_atomic_lines`; idiomatic Round-0 Python is preserved verbatim (`_step_k`/`_cond_k`/`_wcond_k` are never injected by `M4`).
- **Anti-Rubber-Stamp Ceiling:** Untested behavioral helpers passing only AST/arity gates MUST receive `structural_only=True` and `certainty_u < 0.70`, never `>= 0.85`.
- **Shielded Passing Nodes:** Previously verified `Rung 0` nodes (`>= 0.99`) or unimplicated passing nodes are never blamed or overwritten.
- **No Silent Conflict Erasure:** Non-crashing `M3B`-vs-`M3C` mismatches on `m3c` suites always survive into `ActiveRCGCircuit` and `ProposeGlobalUpdate` with `CONFLICT_FLAGGED_M3B_VS_M3C` tagging.

## design

```yaml
inputs:
  - name: self
    type: M4LaboratoryVerificationModule
    description: "Zero-LLM M4 verification module instance."
  - name: envelope
    type: RCGReferenceEnvelope
    description: "Inbound reference-only packet from laboratory_liaison targeting one node."
  - name: bridge
    type: TwoRCGBridge
    kw_only: true
    description: "Central Active RCG hub bridge for O(1) dereference and Write-Before-Send commits."
  - name: m4_lab_toolset
    type: Any
    kw_only: true
    description: "Deterministic evaluation, witness enrichment, and StratifiedMaxSAT toolset."
  - name: round_idx
    type: int
    default: "0"
    kw_only: true
    description: "Zero-based verification round index."
  - name: leaf_probe_runner
    type: Optional[Callable[[str, str], Tuple[int, str, str]]]
    default: "None"
    kw_only: true
    description: "Optional isolated subprocess/Cloud Tower probe runner."
  - name: verified_shield
    type: bool
    default: "False"
    kw_only: true
    description: "When True, preserves already-verified Rung 0 node code without re-execution."
outputs:
  name: verdict_envelope
  type: RCGReferenceEnvelope
  description: "Validated reference-only envelope carrying @rcg/lab/* verdict, blame, and conflict refs."
raises:
  - type: ReferenceOnlyViolationError
    description: "Raised if inbound or outbound envelopes fail strict @rcg/... validation."
  - type: ValueError
    description: "Raised if candidate node exceeds max_isolated_lines + 15 monolithic budget."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict
    name: blame_and_verdict
    contract: "stamp_rung0_observation / route_implicated_subnode_blame / classify_structural_vs_behavioral_tier"
    description: "Classifies structural-only vs behavioral certainty and commits Rung 0 and blames_sub_node edges."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
    name: belief_revision
    contract: "revise_stratified_beliefs / archive_falsification_witness"
    description: "Revises StratifiedMaxSAT beliefs and preserves CONFLICT_FLAGGED_M3B_VS_M3C records."
```

Phase B target: `Research/pyramid_graph_model/mind/m4_laboratory_verification.py` (`M4LaboratoryVerificationModule.verify_node_bottom_up`; compat `PerNodeLabVerifier.verify_node` / `_verify_single_round`).
