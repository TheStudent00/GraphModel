---
id: graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.strip_eta_from_text.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.communication_protocol.reference_envelope.strip_eta_from_text

1. Strips ETA/budget tokens and `key=value` / `key: value` phrases (`eta_build=5`, `eta_ticks: 7`, `hidden_budget=12`, `turns_remaining=3`) via `_ETA_TEXT_RE`.
2. Collapses double spaces left by removal and strips leading/trailing whitespace.
3. Returns `""` safely when given a non-`str` input.
