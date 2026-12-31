---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.MultiAxisInputCertainty
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: MultiAxisInputCertainty
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_0_MultiAxisInputCertainty/CORE_0_5_0_3_0_MultiAxisInputCertainty.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_0 — MultiAxisInputCertainty

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.MultiAxisInputCertainty
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [certainty](../CORE_0_5_0_3_certainty.md)

## sub_nodes

*(none — leaf node)*

## definition

Full 21-field `@dataclass` capturing the deterministic 7-axis mechanical certainty profile for a single `Reflective Call Graph` evidence item, dereferenced `RCGReferenceEnvelope` target, `RCGConnector` binding, or `circuit.received_context` entry. Encodes all 7 orthogonal `(value, tier)` axis pairs (`direct`, `assoc`, `axiom`, `scope`, `coverage`, `polarity`, `freshness`) alongside coupled outputs (`composite_u`, `certainty_f`, `attention_gain`, `rung_band`, `action_directive`).

## rcg_reads_and_writes

- **Reads:** Populated from axis evaluators (`compute_direct_empirical_axis`, `compute_directional_association_axis`, `compute_external_axiom_axis`, `compute_scope_applicability_axis`, `compute_coverage_completeness_axis`, `compute_polarity_axis`, `compute_temporal_freshness_axis`) and `stepping_certainty_continuum` / `rung_band_from_u`.
- **Writes:** Serialized via `dataclasses.asdict` into `TwoRCGBridge.build_active_rcg2_context()['headers'][i]['multi_axis_certainty']`, attached to `WarmHeader.metadata` and `@rcg/node/*` diagnostics, and rendered by `format_certainty_structured_header` and `format_certainty_annotated_statement`.

## algorithm_and_branching

1. Store 13 required positional fields in exact declaration order: `source_kind: str`, `source_node_id: str`, `direct_u: float`, `direct_tier: str`, `assoc_u: float`, `assoc_tier: str`, `axiom_u: float`, `axiom_tier: str`, `composite_u: float`, `certainty_f: float`, `attention_gain: float`, `rung_band: int`, `action_directive: str`.
2. Store 8 defaulted orthogonal axis fields (preserving backward-compatible 3-axis positional construction): `scope_u: float = 1.0`, `scope_tier: str = "VERIFIED_LOCAL_SCOPE"`, `coverage_u: float = 1.0`, `coverage_tier: str = "EXACT_WITNESS_BOUNDARY"`, `polarity_val: float = 1.0`, `polarity_tier: str = "CONSTRUCTIVE_PRESCRIPTION"`, `freshness_u: float = 1.0`, `freshness_tier: str = "FRESH_CURRENT_EPOCH"`.
3. Enforce precision conventions at construction in `evaluate_multi_axis_input_certainty` and `_parse_existing_header`: `composite_u in [0.0, 1.0]` rounded to `4` decimal places, `certainty_f` rounded to `6` decimal places, all axis floats rounded to `4` decimal places, and `rung_band` in `{0, 1, 2, 3}`.

## edge_cases_and_invariants

- **Backward Compatibility:** Keeping the 8 axes 4..7 fields defaulted after `action_directive` allows callers that pass only the original 13 positional fields to construct valid `MultiAxisInputCertainty` records without `TypeError`.
- **Polarity Domain:** Unlike the `[0.0, 1.0]` probability axes, `polarity_val` spans `[-1.0, +1.0]` (`-1.00`, `-0.85`, `0.00`, `+1.00`) so hard vetoes remain distinct from constructive prescriptions.
- **Zero-LLM Purity:** Contains zero LLM-authored floats or self-reported confidence strings.

## design

```yaml
decorator: dataclass
bases: []
inputs:
  - name: source_kind
    type: str
  - name: source_node_id
    type: str
  - name: direct_u
    type: float
  - name: direct_tier
    type: str
  - name: assoc_u
    type: float
  - name: assoc_tier
    type: str
  - name: axiom_u
    type: float
  - name: axiom_tier
    type: str
  - name: composite_u
    type: float
  - name: certainty_f
    type: float
  - name: attention_gain
    type: float
  - name: rung_band
    type: int
  - name: action_directive
    type: str
  - name: scope_u
    type: float
    default: 1.0
  - name: scope_tier
    type: str
    default: VERIFIED_LOCAL_SCOPE
  - name: coverage_u
    type: float
    default: 1.0
  - name: coverage_tier
    type: str
    default: EXACT_WITNESS_BOUNDARY
  - name: polarity_val
    type: float
    default: 1.0
  - name: polarity_tier
    type: str
    default: CONSTRUCTIVE_PRESCRIPTION
  - name: freshness_u
    type: float
    default: 1.0
  - name: freshness_tier
    type: str
    default: FRESH_CURRENT_EPOCH
outputs:
  - name: instance
    type: MultiAxisInputCertainty
raises: []
co_nodes:
  - evaluate_multi_axis_input_certainty
  - annotate_slot_certainty_directive
  - compute_stepping_sine_continuum
sub_nodes: []
```

**Python Signature:**
```python
@dataclass
class MultiAxisInputCertainty:
    source_kind: str
    source_node_id: str
    direct_u: float
    direct_tier: str
    assoc_u: float
    assoc_tier: str
    axiom_u: float
    axiom_tier: str
    composite_u: float
    certainty_f: float
    attention_gain: float
    rung_band: int
    action_directive: str
    scope_u: float = 1.0
    scope_tier: str = "VERIFIED_LOCAL_SCOPE"
    coverage_u: float = 1.0
    coverage_tier: str = "EXACT_WITNESS_BOUNDARY"
    polarity_val: float = 1.0
    polarity_tier: str = "CONSTRUCTIVE_PRESCRIPTION"
    freshness_u: float = 1.0
    freshness_tier: str = "FRESH_CURRENT_EPOCH"
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (`MultiAxisInputCertainty`; compat: `Research/pyramid_graph_model/rcg_input_certainty.py`).
