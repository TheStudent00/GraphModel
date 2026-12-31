---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.compute_kv_attention_gains
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: compute_kv_attention_gains
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_2_active_circuit/node_0_5_0_2_0_ActiveRCGCircuit/node_0_5_0_2_0_3_compute_kv_attention_gains/CORE_0_5_0_2_0_3_compute_kv_attention_gains.md
super_node:
    name: ActiveRCGCircuit
    path: ../CORE_0_5_0_2_0_ActiveRCGCircuit.md
sub_nodes: []
---

# CORE 0_5_0_2_0_3 — compute_kv_attention_gains

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.compute_kv_attention_gains
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ActiveRCGCircuit](../CORE_0_5_0_2_0_ActiveRCGCircuit.md)

## sub_nodes

*(none — leaf node)*

## definition

Projects continuous `WarmHeader.certainty` through the smooth tri-coupled stepping-sine continuum (`stepping_certainty_continuum`, `continuum_derivative`, `compute_rung_and_inertia`) into `4D` KV `attention_gain_v1` multipliers (`gain = 0.25 + 1.75 * f(u)`, `log_gain = log(gain)`), strictly zeroing/damping falsified nodes (`status == 'falsified'`) and triggering `maybe_differentiate` on hot mismatch frontiers.

## rcg_reads_and_writes

- **Reads:** `self.headers` (filtered by `node_ids` if provided), `self.alpha` (default `0.65`), `self.num_rungs` (default `4`), `self.differentiate_tension_threshold` (default `0.65`).
- **Writes:** May mutate `hdr.archetype_ptr` / `hdr.metadata['differentiated']` via `maybe_differentiate` on hot frontiers (`mismatch_tension >= threshold`); returns `Dict[str, Dict[str, float]]`.

## algorithm_and_branching

1. Select `headers = [self.headers[nid] for nid in node_ids if nid in self.headers]` if `node_ids is not None` else `list(self.headers.values())`.
2. For each `hdr`: if `hdr.mismatch_tension >= self.differentiate_tension_threshold`, ensure `self.maybe_differentiate(hdr.node_id)`.
3. **Falsified-Node Zero/Damp Branch:** If `hdr.status == 'falsified'`, emit `gain = 0.0` (hard-damped veto; `certainty_f = 0.0`, `plasticity_multiplier = 0.0`, `log_gain = -1e9` or suppressed floor) so 0 falsified nodes leak positive attention gains.
4. **Active-Node Continuum Branch:** Compute `f_u = u - (alpha / (2 * pi * N)) * sin(2 * pi * N * u)`, `deriv = 1 - alpha * cos(2 * pi * N * u)`, `gain = 0.25 + 1.75 * f_u`, `log_gain = math.log(gain)`, `plasticity_multiplier = 1.0 - f_u`, and `rung_band` (`0..3`), rounding floats to 6 decimal places.

## edge_cases_and_invariants

- **Strict Monotonicity & Smoothness:** For `alpha in [0.0, 0.99]`, `f'(u) >= 1 - alpha > 0`; across `0.01` increments of `u in [0, 1]`, `gain` advances strictly monotonically with delta `< 0.05`.
- **Zero Falsified Positive Gain:** Any `WarmHeader` with `status == 'falsified'` strictly yields `gain <= 0.0`.

## design

```yaml
inputs:
  - name: "node_ids"
    type: "Optional[Sequence[str]]"
    default: null
outputs:
  - name: "return"
    type: "Dict[str, Dict[str, float]]"
```

```python
def compute_kv_attention_gains(
    self,
    node_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, float]]:
```

Phase B target: `Research/pyramid_graph_model/rcg/active_circuit.py (compat: Research/proto_graph_model/active_rcg_circuit.py)`.
