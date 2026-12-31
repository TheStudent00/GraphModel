---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.record_m3b_vs_m3c_conflict
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: record_m3b_vs_m3c_conflict
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_4_belief_revision/node_0_5_0_4_5_record_m3b_vs_m3c_conflict/CORE_0_5_0_4_5_record_m3b_vs_m3c_conflict.md
super_node:
    name: belief_revision
    path: ../CORE_0_5_0_4_belief_revision.md
sub_nodes: []
---

# CORE 0_5_0_4_5 — record_m3b_vs_m3c_conflict

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.record_m3b_vs_m3c_conflict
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

Records first-class epistemic disagreement whenever `M3B` implementation and `M3C` authored tests disagree on a non-crashing value or expected-exception expectation (`is_non_crashing_value_mismatch`) without an authoritative `Rung 0` or `M1` worked example. Writes a `CONFLICT_FLAGGED_M3B_VS_M3C` node and typed `m3b_vs_m3c_conflict` `RCGConnector` edge into `ActiveRCGCircuit`, strictly forbidding silent test deletion.

## rcg_reads_and_writes

- **Reads:** `node` spec (`node_id`, `name`, `definition`/`summary`), `BehavioralVerificationResult.failures`, `test_code`, `test_source`, `raw_trace`, `ActiveRCGCircuit`, and `RCGConnectorRegistry`.
- **Writes:** Registers conflict node `@rcg/conflict/<node_slug>/<idx>` (`status="CONFLICT_FLAGGED_M3B_VS_M3C"` in conflict payload / `WarmHeader.metadata["conflict_status"] = "CONFLICT_FLAGGED_M3B_VS_M3C"`), binds `m3b_vs_m3c_conflict` `RCGConnector` edge between the `M3B` code node and `M3C` test node, flags `needs_reevaluation` / `disputed`, and returns `List[ModuleConflictReport]`.

## algorithm_and_branching

1. **Eligibility Gate:** Check `is_non_crashing_value_mismatch(failures)` — non-empty `failures` where every failure's `error_type` is `"AssertionError"` or `"ExpectedExceptionMissing"` — and confirm `test_source == "m3c"` (no authoritative `Rung 0` / `M1` worked-example override).
2. **Build Deterministic `ModuleConflictReport` List:** Via `build_conflict_reports(node, failures, test_code=..., raw_trace=...)`, extract `m3b_actual`, `m3c_expected`, `m3c_test_excerpt` (up to 400 chars), `m4_raw_trace` (up to 800 chars), `error_type`, `test_name`, and `status="CONFLICT_FLAGGED_M3B_VS_M3C"`.
3. **Register Conflict Node & `m3b_vs_m3c_conflict` Connector:** Register conflict node `@rcg/conflict/<node_slug>` in `ActiveRCGCircuit` (with `metadata={"status": "CONFLICT_FLAGGED_M3B_VS_M3C", "reports": [...]}` and `mismatch_tension=0.75`, triggering CoW differentiation) and bind `m3b_vs_m3c_conflict` edge connecting the `M3B` implementation node, `M3C` test node, and conflict node.
4. **Anti-Silent-Deletion Guarantee:** Preserve all failing `M3C` test cases verbatim inside `m3c_test_excerpt` and `conflict_reports`, tagging `verdict_note` and `report` with `CONFLICT_FLAGGED_M3B_VS_M3C` for `M4` and `M5` final delivery disclosure.

## edge_cases_and_invariants

- **Crash / Syntax Failure Separation:** Crashing exceptions (`SyntaxError`, `TypeError`, `NameError`, `ZeroDivisionError`) fail `is_non_crashing_value_mismatch` and route directly to `M3B` repair rather than creating a `CONFLICT_FLAGGED_M3B_VS_M3C` dispute.
- **Fallback Conflict Record:** When `is_non_crashing_value_mismatch` is True on `test_source == "m3c"` without structured `failures` objects, emit a fallback `ModuleConflictReport` carrying `eff_test_code[:400]` and `last_report[:800]` so no dispute is silently lost.
- **Authoritative `M1` Worked Example Precedence:** If an explicit `Rung 0` / `M1` worked example exists (`test_source != "m3c"`), `M4` enforces the `Rung 0` oracle directly rather than flagging an `M3B`-vs-`M3C` tie.

## design

```yaml
decorator: null
inputs:
  - name: node
    type: Any
  - name: failures
    type: Sequence[Any]
  - name: circuit
    type: Optional[ActiveRCGCircuit]
    default: null
  - name: connector_registry
    type: Optional[RCGConnectorRegistry]
    default: null
  - name: test_code
    type: str
    default: ""
  - name: raw_trace
    type: str
    default: ""
  - name: test_source
    type: str
    default: m3c
outputs:
  - name: conflict_reports
    type: List[Dict[str, Any]]
raises: []
co_nodes:
  - revise_stratified_beliefs
  - archive_falsified_node
sub_nodes: []
```

**Python Signature:**
```python
def record_m3b_vs_m3c_conflict(
    node: Any,
    failures: Sequence[Any],
    *,
    circuit: Optional[ActiveRCGCircuit] = None,
    connector_registry: Optional[RCGConnectorRegistry] = None,
    test_code: str = "",
    raw_trace: str = "",
    test_source: str = "m3c",
) -> List[Dict[str, Any]]:
```

Phase B target: `Research/pyramid_graph_model/rcg/belief_revision.py` (compat: `general_lab_verifier.py` & `per_node_lab_verifier.py`).
