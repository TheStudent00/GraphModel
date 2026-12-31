---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol

1. Every internal handoff across `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` passes `assert_reference_only_envelope` (`0` raw payload leaks).
2. Only `M1` entry and `M5` exit operate as outer-door exceptions.
