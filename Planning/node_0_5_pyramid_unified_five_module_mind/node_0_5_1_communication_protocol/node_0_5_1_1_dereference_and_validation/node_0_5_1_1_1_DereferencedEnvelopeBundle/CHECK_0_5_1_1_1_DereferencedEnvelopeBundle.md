---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.DereferencedEnvelopeBundle.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.dereference_and_validation.DereferencedEnvelopeBundle

1. Frozen dataclass exposes all 8 typed fields with `neighborhood_edges` stored as an immutable `tuple`.
2. Passing a `DereferencedEnvelopeBundle` into `assert_reference_only_envelope` fails loudly with `NON_ENVELOPE_OBJECT` so dereferenced bundles can never be re-sent as inter-module messages.
