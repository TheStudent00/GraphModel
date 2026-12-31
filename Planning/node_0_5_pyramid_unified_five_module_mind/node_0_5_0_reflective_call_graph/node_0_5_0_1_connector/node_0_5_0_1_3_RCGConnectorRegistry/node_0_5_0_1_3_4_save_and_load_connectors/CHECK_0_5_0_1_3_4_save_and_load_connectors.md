---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.save_and_load_connectors.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.save_and_load_connectors

1. On a 120-line function `RCGLineRelationalGraph`, `measure_space_efficiency()` reports `reduction_ratio >= 0.65`, `num_connectors == 10`, and `shared_connector_bytes < naive_embedded_bytes`.
2. `save_connectors(path)` -> `load_connectors(path)` preserves `len(connectors)`, `len(bindings)`, `instance_payload_ref`, and `outgoing`/`incoming` indices identically.
