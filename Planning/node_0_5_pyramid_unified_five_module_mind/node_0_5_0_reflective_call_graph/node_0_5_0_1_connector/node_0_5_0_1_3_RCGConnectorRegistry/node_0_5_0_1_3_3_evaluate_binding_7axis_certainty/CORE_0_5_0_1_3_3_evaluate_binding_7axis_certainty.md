---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.evaluate_binding_7axis_certainty
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: evaluate_binding_7axis_certainty
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_3_RCGConnectorRegistry/node_0_5_0_1_3_3_evaluate_binding_7axis_certainty/CORE_0_5_0_1_3_3_evaluate_binding_7axis_certainty.md
super_node:
    name: RCGConnectorRegistry
    path: ../CORE_0_5_0_1_3_RCGConnectorRegistry.md
sub_nodes: []
---

# CORE 0_5_0_1_3_3 — evaluate_binding_7axis_certainty

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.evaluate_binding_7axis_certainty
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [RCGConnectorRegistry](../CORE_0_5_0_1_3_RCGConnectorRegistry.md)

## sub_nodes

*(none — leaf node)*

## definition

Evaluates the `[0_5_0_3]` 7-axis mechanical certainty profile (`MultiAxisInputCertainty`) on a `ConnectorBinding` by coupling its shared `RCGConnector.base_certainty_profile` with live `ActiveRCGCircuit` hop topology, git commit freshness, local scope contract overrides, and verification check counts.

## rcg_reads_and_writes

- **Reads:** `self.get_connector(binding.connector_id)` (`default_source_kind`, `base_certainty_profile`, `semantic_rule`, `archetype_slug`), optional `ActiveRCGCircuit` (`[0_5_0_2]`), `binding.commit_epoch`, `binding.pyramid_weight`, and `evaluate_multi_axis_input_certainty` (`[0_5_0_3]`).
- **Writes:** None (returns computed `MultiAxisInputCertainty` with weight-scaled `attention_gain`).

## algorithm_and_branching

1. Fetch `conn = self.get_connector(binding.connector_id)` and `prof = conn.base_certainty_profile`.
2. Compute `scope_conflict = bool(local_contract_overrides or prof.get('scope_mode') == 'LOCAL_CONTRACT_OVERRIDDEN' or conn.archetype_slug == 'overrides_local_scope_of')`.
3. Delegate to `evaluate_multi_axis_input_certainty(conn.default_source_kind, source_node_id=binding.src_node_id, focal_node_id=binding.dst_node_id, circuit=circuit, passed_checks=passed_checks, total_checks=total_checks, verified_rung0=bool(prof.get('verified_rung0', False)), solver_refuted=bool(prof.get('solver_refuted', False)), is_spec_locked=bool(prof.get('is_spec_locked', False)), is_solver_proven=bool(prof.get('is_solver_proven', False)), is_stdlib_fact=bool(prof.get('is_stdlib_fact', False)), statement_text=statement_text or conn.semantic_rule, active_contract_text=active_contract_text, scope_override_conflict=scope_conflict, is_exhaustive_proof=bool(prof.get('is_exhaustive_proof', False)), evidence_commit_sha=binding.commit_epoch, current_commit_sha=current_commit_sha, upstream_contract_changed=upstream_mutated)`.
4. Clamp `weight = max(0.0, float(binding.pyramid_weight))`; if `weight != 1.0`, scale `certainty.attention_gain = round(certainty.attention_gain * weight, 4)` and return `certainty`.

## edge_cases_and_invariants

- **Zero-LLM Purity:** All 7 axes (`direct`, `assoc`, `axiom`, `scope`, `coverage`, `polarity`, `freshness`) are scored mechanically without LLM calls.
- **Override Suppression:** `overrides_local_scope_of` forces `scope_tier == 'LOCAL_CONTRACT_OVERRIDDEN'` and `composite_u <= 0.25`.
- **Non-Negative Weight Scaling:** `max(0.0, float(binding.pyramid_weight))` prevents negative gains.

## design

```yaml
inputs:
  - name: "binding"
    type: "ConnectorBinding"
  - name: "circuit"
    type: "Optional[ActiveRCGCircuit]"
    default: null
  - name: "current_commit_sha"
    type: "str"
    default: ""
  - name: "upstream_mutated"
    type: "bool"
    default: false
  - name: "local_contract_overrides"
    type: "bool"
    default: false
  - name: "passed_checks"
    type: "int"
    default: 0
  - name: "total_checks"
    type: "int"
    default: 0
  - name: "active_contract_text"
    type: "str"
    default: ""
  - name: "statement_text"
    type: "str"
    default: ""
outputs:
  - name: "return"
    type: "MultiAxisInputCertainty"
raises:
  - KeyError
```

```python
def evaluate_binding_7axis_certainty(
    self,
    binding: ConnectorBinding,
    *,
    circuit: Optional[ActiveRCGCircuit] = None,
    current_commit_sha: str = "",
    upstream_mutated: bool = False,
    local_contract_overrides: bool = False,
    passed_checks: int = 0,
    total_checks: int = 0,
    active_contract_text: str = "",
    statement_text: str = "",
) -> MultiAxisInputCertainty:
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
