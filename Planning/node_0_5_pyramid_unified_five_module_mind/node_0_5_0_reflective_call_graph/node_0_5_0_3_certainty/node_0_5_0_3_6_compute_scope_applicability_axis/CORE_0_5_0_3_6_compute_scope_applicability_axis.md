---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_scope_applicability_axis
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: compute_scope_applicability_axis
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_6_compute_scope_applicability_axis/CORE_0_5_0_3_6_compute_scope_applicability_axis.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_6 — compute_scope_applicability_axis

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_scope_applicability_axis
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [certainty](../CORE_0_5_0_3_certainty.md)

## sub_nodes

*(none — leaf node)*

## definition

Axis 4 (`SCOPE`) deterministic evaluator checking whether an evidence item or prior rule applies within the focal node's local `Rung 1` contract scope (`active_contract_text`). Recognizes plain-English interface keys emitted by `M3A` and `M3B` (`related_signature`, `related_contract`, `purpose`, `required_helper_calls`, `shared_interfaces`) alongside identifier overlap, and damps out-of-scope attractors (`LOCAL_CONTRACT_OVERRIDDEN = 0.12`) whenever local contract rules explicitly override general priors.

## rcg_reads_and_writes

- **Reads:** `source_kind`, `statement_text`, `active_contract_text` (assembled from `contract_signature`, `definition`, `related_signature`, `related_contract`, `purpose`, `required_helper_calls`, `shared_interfaces`), and `scope_override_conflict` (also set by `RCGConnector` `overrides_local_scope_of` edges).
- **Writes:** Supplies `(scope_u, scope_tier)` to `evaluate_multi_axis_input_certainty`, triggering hard damping (`composite_u <= 0.22`, `attention_gain <= 0.32`) when `scope_tier == "LOCAL_CONTRACT_OVERRIDDEN"`.

## algorithm_and_branching

1. Lowercase `stmt_low = str(statement_text or "").lower()` and `contract_low = str(active_contract_text or "").lower()`.
2. Check explicit override markers: `"[out_of_scope_override]" in stmt_low or "scope_conflict:" in stmt_low`.
3. When `contract_low` is non-empty, detect semantic override conflicts:
   - **Bool-vs-Int Exclusion Conflict:** `contract_low` contains (`"distinct from int"`, `"exclude_bool"`, `"exclude bool"`, `"true == 1 -> false"`, `"reject bool"`, `"bool != int"`, `"not isinstance"`) AND `stmt_low` promotes bool-as-int (`"isinstance(true, int)"`, `"isinstance("`, `"true == 1"`, `"allow_bool"`, `"bool is a subclass of int"`, `"bool is int"`) without exclusion tokens.
   - **Strictness Conflict:** `contract_low` requires strict raising (`"strict=true"`, `"strict: bool = true"`, `"raise"`, `"strict = true"`) AND `stmt_low` assumes lenient defaults (`"strict=false"`, `"strict: bool = false"`, `"return none"`, `"default none"`).
4. If `scope_override_conflict` or any conflict flag is True -> return `(0.12, "LOCAL_CONTRACT_OVERRIDDEN")`.
5. If `kind in ("spec_axiom", "lab_counterexample", "failure_witness", "solver_refutation", "trimmed_tree_refutation", "solver_proven_solution")` -> return `(1.00, "VERIFIED_LOCAL_SCOPE")`.
6. If `contract_low` is non-empty, extract identifier tokens `_IDENT_RE = r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b"` excluding `_STOP_IDENTS` (preserving plain-English contract/interface keys); if `c_idents & s_idents` is non-empty -> return `(1.00, "VERIFIED_LOCAL_SCOPE")`.
7. If `kind in ("conode_contract", "callable_profile")` -> return `(0.88, "COMPATIBLE_NEIGHBOR_SCOPE")`; else `(0.65, "GENERAL_UNSCOPED")`.

## edge_cases_and_invariants

- **Plain-English Interface Key Preservation:** `_STOP_IDENTS` excludes generic Python keywords (`def`, `return`, `none`, `true`, `false`, `bool`, `int`, `str`, `list`, `dict`, `float`, `tuple`, `node`, `spec`, `this`, `that`, `with`, `from`, `import`, `must`), leaving domain identifiers and plain-English contract tokens (`related_signature`, `related_contract`, `purpose`, `required_helper_calls`, `shared_interfaces`) active for overlap matching.
- **Non-Conflicting Exclusion Statements:** If `stmt_low` itself mentions `"exclude_bool"` / `"reject bool"`, it is not misclassified as a bool-as-int conflict.

## design

```yaml
decorator: null
inputs:
  - name: source_kind
    type: str
  - name: statement_text
    type: str
    default: ""
  - name: active_contract_text
    type: str
    default: ""
  - name: scope_override_conflict
    type: bool
    default: false
outputs:
  - name: scope_u
    type: float
  - name: scope_tier
    type: str
raises: []
co_nodes:
  - evaluate_multi_axis_input_certainty
  - compute_external_axiom_axis
sub_nodes: []
```

**Python Signature:**
```python
def compute_scope_applicability_axis(
    source_kind: str,
    statement_text: str = "",
    *,
    active_contract_text: str = "",
    scope_override_conflict: bool = False,
) -> Tuple[float, str]:
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
