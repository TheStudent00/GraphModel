---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.project_to_active_circuit.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.project_to_active_circuit

1. Projecting 2 bindings (`guards_reachability_of`, `verifies_contract`) onto an empty `ActiveRCGCircuit` registers endpoints, creates `len(circuit.edges) == 2`, and returns `2`.
2. Calling `project_to_active_circuit` twice leaves `len(circuit.edges) == 2` (zero duplicates).
3. `import_from_active_circuit(circuit, commit_epoch='e1')` restores both exact `@rcg/connector/guards_reachability_of` and `@rcg/connector/verifies_contract` bindings via edge metadata.
