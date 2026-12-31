---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_polarity_axis
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: compute_polarity_axis
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_8_compute_polarity_axis/CORE_0_5_0_3_8_compute_polarity_axis.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_8 — compute_polarity_axis

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.compute_polarity_axis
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

Axis 6 (`POLARITY`) deterministic evaluator separating constructive prescriptions (`+1.00`) from hard negative constraints/refutations (`-1.00`), falsifying empirical counterexamples (`-0.85`), and neutral advisory hypotheses (`0.00`), preventing synthesis from copying error-output tokens as target behavior.

## rcg_reads_and_writes

- **Reads:** `source_kind` and `statement_text` from `infer_and_annotate_context_item`, `RCGConnector.base_certainty_profile`, and `evaluate_multi_axis_input_certainty`.
- **Writes:** Supplies `(polarity_val, polarity_tier)` to `MultiAxisInputCertainty`, driving `HARD_VETO_ONLY` / `FALSIFYING_COUNTEREXAMPLE_VETO` directives and `plain_english_reliability_label` failure warnings.

## algorithm_and_branching

1. Normalize `kind = str(source_kind or "").strip()`.
2. If `kind in ("solver_refutation", "trimmed_tree_refutation", "negative_constraint")`: return `(-1.00, "HARD_VETO_ONLY")`.
3. If `kind in ("lab_counterexample", "failure_witness")`: return `(-0.85, "FALSIFYING_COUNTEREXAMPLE_VETO")`.
4. If `kind in ("spec_axiom", "solver_proven_solution", "stdlib_fact", "callable_profile", "conode_contract")`: return `(1.00, "CONSTRUCTIVE_PRESCRIPTION")`.
5. Otherwise return `(0.00, "ADVISORY_HYPOTHESIS")`.

## edge_cases_and_invariants

- **Negative Polarity with High Certainty:** A `solver_refutation` has `direct_u=1.00` (high epistemic certainty that the pattern is wrong) paired with `polarity_val=-1.00` (hard veto); downstream `certainty_to_attention_gain` and `plain_english_reliability_label` use both fields together so error patterns are never imitated as target outputs.
- **Neutral Advisory Default:** Unclassified or `m3a_diagnosis` items receive `(0.00, "ADVISORY_HYPOTHESIS")`.

## design

```yaml
decorator: null
inputs:
  - name: source_kind
    type: str
  - name: statement_text
    type: str
    default: ""
outputs:
  - name: polarity_val
    type: float
  - name: polarity_tier
    type: str
raises: []
co_nodes:
  - evaluate_multi_axis_input_certainty
  - certainty_to_attention_gain
  - annotate_slot_certainty_directive
sub_nodes: []
```

**Python Signature:**
```python
def compute_polarity_axis(
    source_kind: str,
    statement_text: str = "",
) -> Tuple[float, str]:
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
