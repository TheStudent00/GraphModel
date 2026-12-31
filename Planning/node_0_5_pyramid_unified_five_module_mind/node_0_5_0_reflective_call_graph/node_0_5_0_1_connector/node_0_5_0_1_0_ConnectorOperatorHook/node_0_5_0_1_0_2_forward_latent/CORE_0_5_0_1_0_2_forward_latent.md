---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.forward_latent
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: forward_latent
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_0_ConnectorOperatorHook/node_0_5_0_1_0_2_forward_latent/CORE_0_5_0_1_0_2_forward_latent.md
super_node:
    name: ConnectorOperatorHook
    path: ../CORE_0_5_0_1_0_ConnectorOperatorHook.md
sub_nodes: []
---

# CORE 0_5_0_1_0_2 — forward_latent

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.forward_latent
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ConnectorOperatorHook](../CORE_0_5_0_1_0_ConnectorOperatorHook.md)

## sub_nodes

*(none — leaf node)*

## definition

Transports a source latent vector `src_vec` (optionally conditioned on `dst_vec`, `binding_weight`, and `attention_gain`) across a shared `RCGConnector` archetype using either an attached `_custom_fn`, `residual_blend` interpolation, or `scalar_gain` multiplication.

## rcg_reads_and_writes

- **Reads:** `self._custom_fn`, `self.mode`, `self.default_gain`, plus inputs `src_vec`, `dst_vec`, `binding_weight`, and `attention_gain` (typically derived from `ConnectorBinding.pyramid_weight` and `MultiAxisInputCertainty.attention_gain`).
- **Writes:** None (pure functional transformation returning a rounded `List[float]` latent vector).

## algorithm_and_branching

1. **Custom Learned Operator Branch:** If `self._custom_fn is not None`, invoke `result = self._custom_fn(src_vec, dst_vec, binding_weight, attention_gain)` and return `[round(float(v), 6) for v in result]`.
2. **Effective Gain Calculation:** Compute `eff_gain = float(self.default_gain) * float(binding_weight) * float(attention_gain)`.
3. **Residual Blend Branch:** If `self.mode == 'residual_blend'` and `dst_vec is not None`, clamp `blend = max(0.0, min(1.0, eff_gain))` and return `[round((1.0 - blend) * float(d) + blend * float(s), 6) for s, d in zip(src_vec, dst_vec)]`.
4. **Default Scalar Gain Branch:** Otherwise return `[round(eff_gain * float(s), 6) for s in src_vec]`.

## edge_cases_and_invariants

- **6-Decimal Determinism:** All output components are rounded via `round(..., 6)` across every branch to guarantee reproducible cross-platform `RCG 2` vector comparisons.
- **Clamped Blend Safety:** In `residual_blend` mode, `blend` is strictly clamped to `[0.0, 1.0]` even when `default_gain * binding_weight * attention_gain > 1.0`.
- **Zero-Length Vector:** Empty `src_vec` returns `[]` without raising `IndexError`.

## design

```yaml
inputs:
  - name: "src_vec"
    type: "Sequence[float]"
  - name: "dst_vec"
    type: "Optional[Sequence[float]]"
    default: null
  - name: "binding_weight"
    type: "float"
    default: 1.0
  - name: "attention_gain"
    type: "float"
    default: 1.0
outputs:
  - name: "return"
    type: "List[float]"
```

```python
def forward_latent(
    self,
    src_vec: Sequence[float],
    dst_vec: Optional[Sequence[float]] = None,
    *,
    binding_weight: float = 1.0,
    attention_gain: float = 1.0,
) -> List[float]:
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
