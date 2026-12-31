---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.route_implicated_subnode_blame
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: route_implicated_subnode_blame
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_laboratory/node_0_5_3_2_blame_and_verdict/node_0_5_3_2_4_VerdictAndBlameRouter/node_0_5_3_2_4_1_route_implicated_subnode_blame/CORE_0_5_3_2_4_1_route_implicated_subnode_blame.md
super_node:
    name: VerdictAndBlameRouter
    path: ../CORE_0_5_3_2_4_VerdictAndBlameRouter.md
sub_nodes: []
---

# CORE 0_5_3_2_4_1 — route_implicated_subnode_blame

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.VerdictAndBlameRouter.route_implicated_subnode_blame
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [VerdictAndBlameRouter](../CORE_0_5_3_2_4_VerdictAndBlameRouter.md)

## sub_nodes

*(none yet)*

## definition

Zero-LLM method on `VerdictAndBlameRouter` (`Research/pyramid_graph_model/laboratory/blame_and_verdict.py`) that attributes a failing `super_node` execution trace, Repair Report diagnosis, or `localize_failing_symbols` (`[0_5_3_2_3]`) output to culprit invoked `sub_node` helpers while excluding exception classes (`[0_5_3_2_1]`) and honoring verified-node shields. Persists blame counterexample nodes (`@rcg/lab/blame/<super_id>/<sub_id>`), typed `blames_sub_node` and `depends_on` `RCGConnector` edges, and `CONFLICT_FLAGGED_M3B_VS_M3C` conflict nodes (`@rcg/lab/conflict/<node_id>/<idx>`) with `conflicts_with` edges into `RCGConnectorRegistry` (`[0_5_0_1]`) and `ActiveRCGCircuit` (`[0_5_0_2]`), returning strictly `@rcg/...` references validated by `assert_reference_only_envelope` (`[0_5_1_1]`) for dispatch back to `M2` (`laboratory_liaison`, `[0_5_4_1_2]`).

## rcg_reads_and_writes

- **Reads:** Dereferences `super_node` candidate code, `sub_node` registry metadata, prior `node_outcomes`, and `M3C` vs. `M3B` failure objects from `[0_5_0_0]` / `[0_5_0_2]`.
- **Writes:** Writes counterexample nodes at `@rcg/lab/blame/<super_id>/<sub_id>`, registers typed `blames_sub_node` (`super_node -> sub_node` blame) and `depends_on` (`super_node -> sub_node` dependency) `RCGConnector` edges into `RCGConnectorRegistry` (`[0_5_0_1]`) and `ActiveRCGCircuit` (`[0_5_0_2]`), and writes `@rcg/lab/conflict/<node_id>/<idx>` (`CONFLICT_FLAGGED_M3B_VS_M3C`) nodes plus `conflicts_with` edges when non-crashing `M3C` value mismatches occur.

## algorithm_and_logic

1. Signature: `route_implicated_subnode_blame(self, *, super_node_id: str, super_symbol_name: str, code: str, failure_report: str, repair_report: str = "", sub_nodes: Sequence[Any] = (), localized_symbols: Optional[Sequence[str]] = None, node_outcomes: Optional[Dict[str, Any]] = None, is_non_crashing_value_mismatch: bool = False, test_source: str = "", conflict_reports: Sequence[Dict[str, Any]] = (), round_idx: int = 0) -> Dict[str, Any]`.
2. Determine candidate `sub_node` symbols from `localized_symbols` (or by invoking `localize_failing_symbols(code, f"{failure_report}\n{repair_report}", ..., node_outcomes=node_outcomes)` from `[0_5_3_2_3]`) intersected with AST/diagnostic invocations (`self.<sym>`, `in <sym>`, `<sym>(`) inside `super_node`.
3. Filter every candidate through `exclude_exception_class_symbols` (`[0_5_3_2_1]`) and the verified-node shield (`prior.passed is True` and (`certainty_u >= 0.99` or neither `in <sym>` nor `<sym>(` in `failure_report`)); never emit blame against an exception class or a shielded node.
4. For each surviving culprit `sub_node` (`sub_id`, `sub_sym`), write a blame counterexample node `@rcg/lab/blame/<super_node_id>/<sub_id>` containing the bounded counterexample trace and expected-vs-observed witness, and bind two typed `RCGConnector` edges in `RCGConnectorRegistry` (`[0_5_0_1]`) projected into `ActiveRCGCircuit` (`[0_5_0_2]`): `blames_sub_node` (`@rcg/lab/blame/<super_node_id>/<sub_id>` -> `<sub_id>`) and `depends_on` (`<super_node_id>` -> `<sub_id>`).
5. When `is_non_crashing_value_mismatch` is `True` and `test_source == "m3c"` (with or without explicit `conflict_reports`), instead of silently dropping failing tests, synthesize/persist `@rcg/lab/conflict/<super_node_id>/<idx>` tagged `CONFLICT_FLAGGED_M3B_VS_M3C` (also calling `record_m3b_vs_m3c_conflict` in `[0_5_0_4]`) and bind a typed `conflicts_with` `RCGConnector` edge between the `M3B` node and `M3C` test node in `ActiveRCGCircuit`.
6. Build and validate an outbound `RCGReferenceEnvelope` (`[0_5_1_0]`, `[0_5_1_1]`) carrying strictly `@rcg/lab/blame/...` and `@rcg/lab/conflict/...` references directed to `laboratory_liaison` (`[0_5_4_1_2]`) and return `{"blame_refs": blame_refs, "conflict_refs": conflict_refs, "implicated_subnode_ids": implicated_ids, "outbound_envelope": envelope, "m4_llm_calls": 0}`.

## edge_cases_and_invariants

- **No Silent Test Deletion:** `CONFLICT_FLAGGED_M3B_VS_M3C` mismatches on `M3C` suites MUST emit `@rcg/lab/conflict/...` nodes and `conflicts_with` edges; failing tests are never discarded.
- **Shield & Exception Respect:** Even if a Repair Report loosely mentions an exception class or a verified-shielded `sub_node` (`certainty_u >= 0.99`), `route_implicated_subnode_blame` MUST skip it so verified nodes are never rewritten.
- **Empty `sub_nodes` Fallback:** If no `sub_node` is implicated after filtering (self-contained `super_node` fault), return `blame_refs=[]` while still preserving any `conflict_refs` and returning a valid reference-only envelope pointing to the `super_node` observation ref.
- **Zero-LLM & Write-Before-Send:** `m4_llm_calls == 0`, and `assert_reference_only_envelope` (`[0_5_1_1]`) runs only after all blame/conflict nodes and connector edges are committed to `[0_5_0]`.

## co_node_boundaries

- **Upstream Premises:** Consumes ranked non-exception, non-shielded fault targets from `localize_failing_symbols` (`[0_5_3_2_3]`) and non-crashing mismatch flags from `code_runner` (`[0_5_3_0]`).
- **Co-Nodes:** Writes edges into `RCGConnectorRegistry` (`[0_5_0_1]`) and `ActiveRCGCircuit` (`[0_5_0_2]`), invokes `record_m3b_vs_m3c_conflict` (`[0_5_0_4]`), and validates envelopes via `assert_reference_only_envelope` (`[0_5_1_1]`).
- **Downstream Dependents:** Returns `@rcg/...` blame and conflict refs inside `LabVerdict` (`[0_5_3_2_0]`) to `laboratory_liaison` (`[0_5_4_1_2]`) so `M2` routes repair to the culprit `sub_node` before re-testing the `super_node`.

## design

```yaml
inputs:
  - name: super_node_id
    type: str
    kw_only: true
    kind: kw_only
    description: Identifier of the failing super_node whose execution implicated sub_node helpers.
  - name: super_symbol_name
    type: str
    kw_only: true
    kind: kw_only
    description: Python symbol name of the failing super_node.
  - name: code
    type: str
    kw_only: true
    kind: kw_only
    description: Assembled or candidate Python code for AST and exception-class filtering.
  - name: failure_report
    type: str
    kw_only: true
    kind: kw_only
    description: Deterministic execution failure report and traceback from code_runner.
  - name: repair_report
    type: str
    default: ""
    kw_only: true
    kind: kw_only
    description: Optional Repair Report diagnostic text referencing invoked sub_node methods.
  - name: sub_nodes
    type: Sequence[Any]
    default: ()
    kw_only: true
    kind: kw_only
    description: Registered sub_node specs or dicts belonging to super_node_id.
  - name: localized_symbols
    type: Optional[Sequence[str]]
    default: null
    kw_only: true
    kind: kw_only
    description: Pre-computed fault localization output from localize_failing_symbols.
  - name: node_outcomes
    type: Optional[Dict[str, Any]]
    default: null
    kw_only: true
    kind: kw_only
    description: Prior verification outcomes per node_id used to enforce verified-node shielding.
  - name: is_non_crashing_value_mismatch
    type: bool
    default: false
    kw_only: true
    kind: kw_only
    description: True when execution did not raise an exception but returned a mismatched value.
  - name: test_source
    type: str
    default: ""
    kw_only: true
    kind: kw_only
    description: Origin of failing tests (for example m3c or worked_examples).
  - name: conflict_reports
    type: Sequence[Dict[str, Any]]
    default: ()
    kw_only: true
    kind: kw_only
    description: Pre-extracted M3B-vs-M3C mismatch records to persist as conflict nodes.
  - name: round_idx
    type: int
    default: 0
    kw_only: true
    kind: kw_only
    description: Verification round index for deterministic conflict and envelope metadata.
outputs:
  name: blame_dispatch
  type: Dict[str, Any]
  description: Dict containing blame_refs (@rcg/lab/blame/...), conflict_refs (@rcg/lab/conflict/...), implicated_subnode_ids, validated outbound_envelope, and m4_llm_calls=0.
raises:
  - type: ValueError
    description: Raised if outbound_envelope fails assert_reference_only_envelope validation.
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.localize_failing_symbols
    name: localize_failing_symbols
    contract: localize_failing_symbols / select_repair_target_respecting_shield
    description: Ranks non-exception, non-shielded culprit symbols.
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
    name: connector
    contract: RCGConnectorRegistry
    description: Persists typed blames_sub_node, depends_on, and conflicts_with connector edges.
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
    name: belief_revision
    contract: record_m3b_vs_m3c_conflict
    description: Records explicit CONFLICT_FLAGGED_M3B_VS_M3C conflict artifacts without dropping failing tests.
  - id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation
    name: dereference_and_validation
    contract: assert_reference_only_envelope
    description: Verifies strictly reference-only @rcg/... outbound dispatch to M2 laboratory_liaison.
```

Phase B target: `Research/pyramid_graph_model/laboratory/blame_and_verdict.py` (compat: `Research/pyramid_graph_model/per_node_lab_verifier.py`).
