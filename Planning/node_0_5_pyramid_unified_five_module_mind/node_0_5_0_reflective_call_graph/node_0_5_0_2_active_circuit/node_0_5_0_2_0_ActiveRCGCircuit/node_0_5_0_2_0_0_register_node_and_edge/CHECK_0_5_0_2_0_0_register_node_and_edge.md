---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.register_node_and_edge.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.ActiveRCGCircuit.register_node_and_edge

1. `add_edge` with an unregistered endpoint raises `KeyError`, and duplicate `(src_id, dst_id, edge_type)` calls merge metadata and take `max(weight)` without growing `len(circuit.edges)`.
2. `attach_deep_payload` routes to `vault.put_node` when `vault` is set and `_in_memory_deep` when `vault is None`.
3. `_load_deep_for_node` increments `_deep_loads_total` by 1 per call.
