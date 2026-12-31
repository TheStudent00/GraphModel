---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: ActiveRCGCircuit
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_2_active_circuit/node_0_5_0_2_0_ActiveRCGCircuit/CORE_0_5_0_2_0_ActiveRCGCircuit.md
super_node:
    name: active_circuit
    path: ../CORE_0_5_0_2_active_circuit.md
sub_nodes:
    - name: register_node_and_edge
      path: node_0_5_0_2_0_0_register_node_and_edge/CORE_0_5_0_2_0_0_register_node_and_edge.md
    - name: pyramid_zoom
      path: node_0_5_0_2_0_1_pyramid_zoom/CORE_0_5_0_2_0_1_pyramid_zoom.md
    - name: propagate_messages
      path: node_0_5_0_2_0_2_propagate_messages/CORE_0_5_0_2_0_2_propagate_messages.md
    - name: compute_kv_attention_gains
      path: node_0_5_0_2_0_3_compute_kv_attention_gains/CORE_0_5_0_2_0_3_compute_kv_attention_gains.md
    - name: apply_maxsat_revision
      path: node_0_5_0_2_0_4_apply_maxsat_revision/CORE_0_5_0_2_0_4_apply_maxsat_revision.md
---

# CORE 0_5_0_2_0 — ActiveRCGCircuit

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [active_circuit](../CORE_0_5_0_2_active_circuit.md)

## sub_nodes

- [register_node_and_edge](node_0_5_0_2_0_0_register_node_and_edge/CORE_0_5_0_2_0_0_register_node_and_edge.md) — Covers `register_node`, `attach_deep_payload`, `_load_deep_for_node`, and `add_edge`.
- [pyramid_zoom](node_0_5_0_2_0_1_pyramid_zoom/CORE_0_5_0_2_0_1_pyramid_zoom.md) — Coarse-to-fine beam search over `WarmHeader.key_sig64`, `mismatch_tension`, and `_hop_distances`.
- [propagate_messages](node_0_5_0_2_0_2_propagate_messages/CORE_0_5_0_2_0_2_propagate_messages.md) — Multi-round (`rounds=2`) certainty-modulated directional & relational message passing into `received_context`.
- [compute_kv_attention_gains](node_0_5_0_2_0_3_compute_kv_attention_gains/CORE_0_5_0_2_0_3_compute_kv_attention_gains.md) — Projects tri-coupled certainty into `4D` KV `attention_gain_v1` multipliers and triggers `maybe_differentiate`.
- [apply_maxsat_revision](node_0_5_0_2_0_4_apply_maxsat_revision/CORE_0_5_0_2_0_4_apply_maxsat_revision.md) — Applies `MaxSATRevisionResult` retractions/survivals onto `WarmHeader` certainty, falsification flags, and tension.

## definition

Living multi-hop `Reflective Call Graph` subgraph circuit managing `WarmHeader` nodes (`headers`), typed `EdgeRecord` connectors (`edges`), optional `SessionSafeNodeVault` persistence (`vault`), in-memory deep payload fallback (`_in_memory_deep`), per-node `received_context` buffers, Copy-on-Write (`CoW`) differentiation (`maybe_differentiate`), `pyramid_zoom`, `propagate_messages`, `compute_kv_attention_gains`, and `apply_maxsat_revision`.

## rcg_reads_and_writes

- **Reads:** `SessionSafeNodeVault`, optional 64-dim `projection_matrix`, `WarmHeader`s, `EdgeRecord`s, and `MaxSATRevisionResult`.
- **Writes:** `self.headers`, `self.edges`, `self._in_memory_deep` (or `self.vault`), `self.received_context`, `self._deep_loads_total`, and `WarmHeader.archetype_ptr` (`private_adapter::<node_id>`) on differentiation.

## algorithm_and_branching

1. Initialize with `vault=None`, `alpha=0.65`, `num_rungs=4`, `differentiate_tension_threshold=0.65`, `projection_matrix=None`, plus empty `headers`, `edges`, `_in_memory_deep`, `received_context`, and `_deep_loads_total=0`.
2. Populate nodes and edges via `register_node`, `attach_deep_payload`, and `add_edge`.
3. Run `propagate_messages(rounds=2, active_seed_ids=..., max_hops=2)` to populate `received_context`, bump mismatch tension, and call `maybe_differentiate(nid)` when `mismatch_tension >= differentiate_tension_threshold`.
4. Run `pyramid_zoom` for selective deep loading, `compute_kv_attention_gains` for `4D` KV multipliers, and `apply_maxsat_revision` to enforce stratified retractions.

## edge_cases_and_invariants

- **Valid Designations & Statuses:** `WarmHeader.__post_init__` enforces `designation in ('super_node', 'node', 'sub_node', 'co_node')` and `status in ('pending', 'solved', 'partial', 'falsified')`, clamping `certainty` and `mismatch_tension` to `[0.0, 1.0]`.
- **CoW Differentiation Idempotency:** `maybe_differentiate(node_id)` returns `False` if `hdr is None`, `hdr.archetype_ptr.startswith('private_adapter::')`, or `hdr.mismatch_tension < differentiate_tension_threshold`.

## design

```yaml
bases: []
inputs:
  - name: "vault"
    type: "Optional[SessionSafeNodeVault]"
    default: null
  - name: "alpha"
    type: "float"
    default: 0.65
  - name: "num_rungs"
    type: "int"
    default: 4
  - name: "differentiate_tension_threshold"
    type: "float"
    default: 0.65
  - name: "projection_matrix"
    type: "Optional[Sequence[Sequence[float]]]"
    default: null
outputs:
  - name: "headers"
    type: "Dict[str, WarmHeader]"
  - name: "edges"
    type: "List[EdgeRecord]"
  - name: "received_context"
    type: "Dict[str, Dict[str, Any]]"
sub_nodes:
  - register_node_and_edge
  - pyramid_zoom
  - propagate_messages
  - compute_kv_attention_gains
  - apply_maxsat_revision
```

```python
class ActiveRCGCircuit:
    def __init__(
        self,
        vault: Optional[SessionSafeNodeVault] = None,
        alpha: float = 0.65,
        num_rungs: int = 4,
        differentiate_tension_threshold: float = 0.65,
        projection_matrix: Optional[Sequence[Sequence[float]]] = None,
    ) -> None:
    def maybe_differentiate(self, node_id: str) -> bool: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/active_circuit.py (compat: Research/proto_graph_model/active_rcg_circuit.py)`.
