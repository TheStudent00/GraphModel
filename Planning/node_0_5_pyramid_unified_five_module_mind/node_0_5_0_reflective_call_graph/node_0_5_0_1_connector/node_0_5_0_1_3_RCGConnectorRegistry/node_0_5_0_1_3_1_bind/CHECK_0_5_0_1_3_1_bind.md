---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.bind.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.RCGConnectorRegistry.bind

1. Binding an unregistered connector slug raises `KeyError`.
2. Re-binding `(cid, src, dst)` updates `pyramid_weight` in place (`len(reg.bindings)` unchanged) and preserves `O(deg)` `outgoing(src)` and `incoming(dst)` counts.
3. Ingesting a `>110`-line `RCGLineRelationalGraph` creates `sub_node_of` and relational bindings without duplicating keys.
