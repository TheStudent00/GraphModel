---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: active_circuit
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_2_active_circuit/CORE_0_5_0_2_active_circuit.md
super_node:
    name: reflective_call_graph
    path: ../CORE_0_5_0_reflective_call_graph.md
sub_nodes:
    - name: ActiveRCGCircuit
      path: node_0_5_0_2_0_ActiveRCGCircuit/CORE_0_5_0_2_0_ActiveRCGCircuit.md
    - name: project_to_active_circuit
      path: node_0_5_0_2_1_project_to_active_circuit/CORE_0_5_0_2_1_project_to_active_circuit.md
    - name: build_active_rcg2_context
      path: node_0_5_0_2_2_build_active_rcg2_context/CORE_0_5_0_2_2_build_active_rcg2_context.md
---

# CORE 0_5_0_2 — active_circuit

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reflective_call_graph](../CORE_0_5_0_reflective_call_graph.md)

## sub_nodes

- [ActiveRCGCircuit](node_0_5_0_2_0_ActiveRCGCircuit/CORE_0_5_0_2_0_ActiveRCGCircuit.md) — Living multi-hop `Reflective Call Graph` subgraph circuit managing `WarmHeader` nodes (`headers`), typed `EdgeRecord` connectors (`edges`), optional `SessionSafeNodeVault` persistence (`vault`), in-memory deep payload fallback (`_in_memory_deep`), per-node `received_context` buffers, Copy-on-Write (`CoW`) differentiation (`maybe_differentiate`), `pyramid_zoom`, `propagate_messages`, `compute_kv_attention_gains`, and `apply_maxsat_revision`.
- [project_to_active_circuit](node_0_5_0_2_1_project_to_active_circuit/CORE_0_5_0_2_1_project_to_active_circuit.md) — Bidirectional synchronization bridge between `RCGConnectorRegistry` compact bindings (`[0_5_0_1]`) and live `ActiveRCGCircuit` edges (`project_to_active_circuit` and `import_from_active_circuit`, invoked via `TwoRCGBridge.project_connectors_to_circuit`), guaranteeing zero dropped or duplicated edges.
- [build_active_rcg2_context](node_0_5_0_2_2_build_active_rcg2_context/CORE_0_5_0_2_2_build_active_rcg2_context.md) — Orchestrates `ActiveRCGCircuit.propagate_messages(rounds=2)` + `pyramid_zoom` + `[0_5_0_3]` 7-axis mechanical certainty `4D` `attention_gain_v1` mapping (`TwoRCGBridge.build_active_rcg2_context`), returning BOTH live 48-layer `RCG 2` KV handles/gains (`latent_ids`, `latent_gains`, `headers`, `prose_leaked: False`) AND non-empty propagated `circuit.received_context` consumed by `M3A`/`M3B`/`M3C`.

## definition

Active multi-hop `Reflective Call Graph` (`RCG`) message-passing engine (`Research/pyramid_graph_model/rcg/active_circuit.py`; compat `Research/proto_graph_model/active_rcg_circuit.py`, `Research/pyramid_graph_model/rcg_connectors.py`, and `Research/pyramid_graph_model/two_rcg_bridge.py`). Elevates the `Reflective Call Graph` from a passive lookup store into the living world-model at the center of `FiveModulePyramidMind`, projecting `RCGConnectorRegistry` bindings into `ActiveRCGCircuit`, running coarse-to-fine `pyramid_zoom`, executing multi-round `propagate_messages` into `circuit.received_context`, computing `4D` KV `attention_gain_v1` weights, and applying `StratifiedMaxSAT` revisions.

## rcg_reads_and_writes

- **Reads:** `WarmHeader` routing headers (`key_sig64`, `certainty`, `mismatch_tension`, `status`), `EdgeRecord`s, `SessionSafeNodeVault`, `RCGConnectorRegistry` bindings, `MultiAxisInputCertainty` (`[0_5_0_3]`), and `MaxSATRevisionResult` (`[0_5_0_4]`).
- **Writes:** `circuit.headers`, `circuit.edges`, `circuit.received_context` buffers, CoW `private_adapter::<node_id>` differentiation flags, `4D` KV `attention_gain_v1` vectors, and synchronized `RCGConnectorRegistry` bindings.

## algorithm_and_branching

1. Register nodes (`WarmHeader`) and typed edges (`EdgeRecord`), or synchronize bidirectionally with `RCGConnectorRegistry` via `project_to_active_circuit` / `import_from_active_circuit`.
2. Run `propagate_messages(rounds=2, active_seed_ids=...)` across `sub_node_of`, `calls`, `co_node_of`, `verifies`, and `falsifies` edges into `circuit.received_context`, blocking falsified nodes from propagating positive beliefs.
3. Run `pyramid_zoom(...)` to scan lightweight `WarmHeader`s and load deep payloads strictly for beam survivors plus sacred `Rung 0` bypass nodes.
4. Project tri-coupled & 7-axis certainty into `4D` KV `attention_gain_v1` weights (zeroing/damping falsified nodes) via `build_active_rcg2_context(...)` and apply `apply_maxsat_revision(...)` after verification.

## edge_cases_and_invariants

- **Zero Falsified Positive Gain Leak:** Falsified nodes (`status == 'falsified'`) never emit positive belief boosts and never receive positive `attention_gain_v1` multipliers.
- **Sacred `Rung 0` Protection:** Nodes with `is_sacred_rung0 == True` cannot be retracted by `apply_maxsat_revision` or tension bumps, and linked `co_node` Rung-0 witnesses always survive `pyramid_zoom`.
- **Zero-Bypass `received_context` Consumption:** `build_active_rcg2_context` surfaces both live `RCG 2` handles/gains and propagated `circuit.received_context` so `M3A`, `M3B`, and `M3C` consume active neighborhood messages.

## design

```yaml
sub_nodes:
  - ActiveRCGCircuit
  - project_to_active_circuit
  - build_active_rcg2_context
co_nodes:
  - graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
  - graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
  - graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty
  - graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision
```

```python
VALID_EDGE_TYPES = ("calls", "sub_node_of", "co_node_of", "verifies", "falsifies")
VALID_STATUSES = ("pending", "solved", "partial", "falsified")
class WarmHeader: ...
class EdgeRecord: ...
class ActiveRCGCircuit: ...
def project_to_active_circuit(self, circuit: ActiveRCGCircuit) -> int: ...
def build_active_rcg2_context(self, focal_node_ids: Sequence[str], backend: Any, query_sig64: Optional[Sequence[float]] = None) -> Dict[str, Any]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/active_circuit.py (compat: Research/proto_graph_model/active_rcg_circuit.py, rcg_connectors.py, two_rcg_bridge.py)`.
