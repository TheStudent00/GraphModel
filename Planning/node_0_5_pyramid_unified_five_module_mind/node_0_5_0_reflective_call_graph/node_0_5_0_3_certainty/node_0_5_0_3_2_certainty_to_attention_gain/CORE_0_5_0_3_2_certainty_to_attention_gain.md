---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.certainty_to_attention_gain
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: certainty_to_attention_gain
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_3_certainty/node_0_5_0_3_2_certainty_to_attention_gain/CORE_0_5_0_3_2_certainty_to_attention_gain.md
super_node:
    name: certainty
    path: ../CORE_0_5_0_3_certainty.md
sub_nodes: []
---

# CORE 0_5_0_3_2 — certainty_to_attention_gain

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.certainty_to_attention_gain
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

Projects smooth continuum certainty `certainty_f`, together with axis polarity (`polarity_tier`), scope override, freshness, coverage, and falsification flags into calibrated `attention_gain_v1` scalar gains and `4D` additive log-gain KV mask weights (`log_gain = ln(gain)`). Guarantees falsified or refuted candidate priors are clamped strictly `<= 0.0` in additive log-gain space so falsified memory can never receive positive attention amplification.

## rcg_reads_and_writes

- **Reads:** `certainty_f`, `direct_u`, `direct_tier`, `axiom_u`, `scope_tier`, `coverage_tier`, `polarity_tier`, `freshness_tier`, and `WarmHeader.status == 'falsified'` / `DeepStackEntry.falsified`.
- **Writes:** Produces `attention_gain` on `MultiAxisInputCertainty`, `per_handle_gains` in `EpistemicRCGAdapter.build_certainty_gated_kv_plan`, `compute_kv_attention_gains` (`gain` and `log_gain`), and slice spans `(start_pos, end_pos, log_gain)` consumed by `colab_kv_gain_hook.build_4d_log_gain_mask` (`attention_gain_v1`).

## algorithm_and_branching

1. Compute baseline tri-coupled scalar gain from smooth certainty `f_u`: `gain = 0.25 + 1.75 * max(0.0, min(1.0, float(certainty_f)))` (spanning `[0.25, 2.00]`).
2. Apply ground-truth and hypothesis bounds:
   - If `direct_u >= 0.98` or `axiom_u >= 0.98`: `gain = max(1.95, gain)`.
   - Else if `direct_tier == "UNVERIFIED_HYPOTHESIS"` and `axiom_u == 0.0`: `gain = min(0.48, gain)`.
3. Apply Axis 4-7 orthogonal modulations:
   - If `scope_tier == "LOCAL_CONTRACT_OVERRIDDEN"`: `gain = min(gain, 0.32)`.
   - Elif `freshness_tier == "STALE_UPSTREAM_CONTRACT_CHANGED"`: `gain = min(gain, 0.55)`.
   - Elif `coverage_tier == "VERSION_SPACE_COLLAPSED"` and `source_kind in ("callable_profile", "partial_sub_node")`: `gain = max(1.95, min(2.25, gain + 0.25))`.
   - Elif `coverage_tier == "CONSISTENT_SPARSE"` and sparse (`0 < total_checks <= 6`, `pool_size == 0`, `not verified_rung0`): `gain = min(gain, 1.45)`.
   - If `polarity_tier == "CONSTRUCTIVE_PRESCRIPTION"` and `axiom_u >= 0.98` and `scope_tier == "VERIFIED_LOCAL_SCOPE"` and `coverage_tier in ("EXHAUSTIVE_PROVEN", "VERSION_SPACE_COLLAPSED")`: `gain = max(2.45, gain)`.
4. Project to `4D` additive log-gain (`attention_gain_v1`): `log_gain = math.log(max(1e-4, min(1e4, gain)))`.
5. **Falsified / Refuted Prior Clamp:** When `falsified=True` or `refuted_prior=True` (a falsified candidate node/code slice, not an active diagnostic warning), clamp `gain = min(gain, 1.0)` and `log_gain = min(0.0, log_gain)` (strictly `<= 0.0`), and mark handle excluded when `exclude_falsified=True`.

## edge_cases_and_invariants

- **Strict Non-Positive Falsified Ceiling:** Under `attention_gain_v1`, any `falsified` or `refuted_prior` entry has `log_gain <= 0.0` (never positive additive attention bias) and is omitted from `ordered_latent_ids` by default.
- **No-Op Fast Path Threshold:** `colab_kv_gain_hook` skips custom 4D mask construction only when all slice `abs(log_gain) <= 1e-6` and `force_4d_mask=False`; calibrated gains (`1.95`, `2.45`, `0.32`, `0.48`) satisfy `abs(log_gain) >> 1e-6`.
- **Non-Positive Numerical Safety:** `gain` is clamped into `[1e-4, 1e4]` before `math.log` so `ValueError: math domain error` is impossible.

## design

```yaml
decorator: null
inputs:
  - name: certainty_f
    type: float
  - name: direct_u
    type: float
    default: 0.5
  - name: direct_tier
    type: str
    default: TESTED_PARTIAL
  - name: axiom_u
    type: float
    default: 0.0
  - name: scope_tier
    type: str
    default: VERIFIED_LOCAL_SCOPE
  - name: coverage_tier
    type: str
    default: EXACT_WITNESS_BOUNDARY
  - name: polarity_tier
    type: str
    default: CONSTRUCTIVE_PRESCRIPTION
  - name: freshness_tier
    type: str
    default: FRESH_CURRENT_EPOCH
  - name: source_kind
    type: str
    default: unverified_context
  - name: falsified
    type: bool
    default: false
  - name: refuted_prior
    type: bool
    default: false
  - name: verified_rung0
    type: bool
    default: false
  - name: pool_size
    type: int
    default: 0
  - name: total_checks
    type: int
    default: 0
outputs:
  - name: gain_packet
    type: Dict[str, float]
raises: []
co_nodes:
  - compute_stepping_sine_continuum
  - evaluate_multi_axis_input_certainty
  - archive_falsified_node
sub_nodes: []
```

**Python Signature:**
```python
def certainty_to_attention_gain(
    certainty_f: float,
    *,
    direct_u: float = 0.5,
    direct_tier: str = "TESTED_PARTIAL",
    axiom_u: float = 0.0,
    scope_tier: str = "VERIFIED_LOCAL_SCOPE",
    coverage_tier: str = "EXACT_WITNESS_BOUNDARY",
    polarity_tier: str = "CONSTRUCTIVE_PRESCRIPTION",
    freshness_tier: str = "FRESH_CURRENT_EPOCH",
    source_kind: str = "unverified_context",
    falsified: bool = False,
    refuted_prior: bool = False,
    verified_rung0: bool = False,
    pool_size: int = 0,
    total_checks: int = 0,
) -> Dict[str, float]:
    # Returns {"gain": float, "log_gain": float}
```

Phase B target: `Research/pyramid_graph_model/rcg/certainty.py` (coupled with `Research/functional_v1/epistemic_rcg_adapter.py` and `colab_kv_gain_hook.py`).
