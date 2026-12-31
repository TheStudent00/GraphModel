---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol

1. Every internal handoff across `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` passes `assert_reference_only_envelope` (`0` raw payload leaks, `0` `M3` ETA leaks).
2. Only `M1` entry (`m1_entry`) and `M5` exit (`m5_exit`) operate as audited outer-door exceptions.
3. Every node in Pillar 1 (`26` folder-backed nodes across levels `2..5`) has its own `CORE`/`CHECK`/`PROGRESS` with zero `has_core: false` or `inline:` blocks.
