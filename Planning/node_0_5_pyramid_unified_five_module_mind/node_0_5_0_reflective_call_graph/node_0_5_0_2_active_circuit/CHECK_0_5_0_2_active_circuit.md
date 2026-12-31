---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit

1. **Registry-to-Circuit Projection Sync:** Deterministic tests verify `project_to_active_circuit` and `import_from_active_circuit` stay synchronized without dropping or duplicating edges.
2. **Active Propagation & Zero-Bypass `received_context` Consumption:** Automated tests verify `ActiveRCGCircuit.propagate_messages(rounds=2, ...)` populates neighbor `circuit.received_context` buffers and that `M3A`, `M3B`, and `M3C` receive and consume non-empty propagated `received_context` payloads whenever connected upstream/co-node facts exist.
3. **Raw Circuit Inspection & Zero Falsified Gains:** On every live run, inspect `ActiveRCGCircuit` headers, edges, and `received_context` outputs to confirm typed edges link `M1`..`M4` artifacts cleanly and `0` falsified nodes leak active positive attention gains.
