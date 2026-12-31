---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.LosslessTrinity.step.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.service_core.LosslessTrinity.step

1. Idle step with default `'Context: active.'` and no priors/circuit edges returns `context_dormant=True` and `core_results['context'] is None`.
2. Step with matched glossary/prior notes or populated `circuit.received_context` wakes `ContextCore` (`context_dormant=False`) and threads its KV handles into `ServiceCore`.
3. Passing a raw-payload dict in `envelope` raises `ValueError` with `0` backend calls.
