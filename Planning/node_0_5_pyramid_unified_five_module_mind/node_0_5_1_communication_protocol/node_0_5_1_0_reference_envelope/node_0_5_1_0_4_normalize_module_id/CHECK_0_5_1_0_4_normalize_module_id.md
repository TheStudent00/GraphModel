---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_module_id.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.normalize_module_id

1. Maps every entry in `MODULE_ALIASES` (`m1`, `m2`/`coordinator`, `m3`/`m3a`/`m3b`/`m3c`/`code_implementation`, `m4`/`lab`, `m5`/`delivery`, `mindseye`) case-insensitively with whitespace trimming to its exact canonical identifier in `CANONICAL_MODULES`.
2. Raises `ValueError` on non-`str` inputs and on unknown module identifiers.
