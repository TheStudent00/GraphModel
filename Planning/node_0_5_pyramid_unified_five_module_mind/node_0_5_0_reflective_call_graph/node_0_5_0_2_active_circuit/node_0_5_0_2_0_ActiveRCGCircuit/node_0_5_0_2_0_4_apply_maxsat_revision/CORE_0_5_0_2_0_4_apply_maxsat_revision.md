---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.apply_maxsat_revision
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: apply_maxsat_revision
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_2_active_circuit/node_0_5_0_2_0_ActiveRCGCircuit/node_0_5_0_2_0_4_apply_maxsat_revision/CORE_0_5_0_2_0_4_apply_maxsat_revision.md
super_node:
    name: ActiveRCGCircuit
    path: ../CORE_0_5_0_2_0_ActiveRCGCircuit.md
sub_nodes: []
---

# CORE 0_5_0_2_0_4 — apply_maxsat_revision

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.apply_maxsat_revision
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

Applies `MaxSATRevisionResult` retractions and survivals from `[0_5_0_4]` directly onto `ActiveRCGCircuit` `WarmHeader`s—marking retracted non-sacred nodes as `status = 'falsified'`, boosting `mismatch_tension` by `+0.50` (clamped at `1.0`), triggering CoW `maybe_differentiate`, and stabilizing surviving beliefs.

## rcg_reads_and_writes

- **Reads:** `revision_result.retracted_node_ids` (and optional `surviving_node_ids`), plus `self.headers`.
- **Writes:** Mutates `hdr.status = 'falsified'`, `hdr.mismatch_tension`, and `hdr.archetype_ptr` via `maybe_differentiate(nid)` on retracted non-sacred nodes; returns `{'retracted_nodes': [...], 'differentiated_nodes': [...]}`.

## algorithm_and_branching

1. Extract `retracted_map = getattr(revision_result, 'retracted_node_ids', None) or []`.
2. For each `nid in retracted_map`: fetch `hdr = self.headers.get(nid)`. If `hdr is None` or `hdr.is_sacred_rung0`, skip (sacred `Rung 0` truth cannot be falsified).
3. Otherwise set `hdr.status = 'falsified'`, `hdr.mismatch_tension = min(1.0, round(hdr.mismatch_tension + 0.50, 6))`, append `nid` to `retracted_nodes`, and if `self.maybe_differentiate(nid)` returns `True`, append `nid` to `differentiated_nodes`.
4. For any `surviving_node_ids` present on `revision_result`, preserve non-falsified status and record survival provenance.
5. Return `{'retracted_nodes': retracted_nodes, 'differentiated_nodes': differentiated_nodes}`.

## edge_cases_and_invariants

- **Sacred `Rung 0` Immunity:** Headers with `metadata.get('verified_rung0')` or `certainty >= 0.95` are never retracted even if listed in `retracted_node_ids`.
- **Missing Node Tolerance:** Unknown `nid` entries in `retracted_node_ids` are safely skipped without `KeyError`.
- **Clamped Tension:** `mismatch_tension` never exceeds `1.0`.

## design

```yaml
inputs:
  - name: "revision_result"
    type: "Any"
outputs:
  - name: "return"
    type: "Dict[str, Any]"
```

```python
def apply_maxsat_revision(self, revision_result: Any) -> Dict[str, Any]:
```

Phase B target: `Research/pyramid_graph_model/rcg/active_circuit.py (compat: Research/proto_graph_model/active_rcg_circuit.py)`.
