---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.orchestrator.FiveModulePyramidMind

1. Verify `FiveModulePyramidMind.__init__` binds `M1`..`M5` onto the same `TwoRCGBridge` instance (`[0_5_0]`) and rejects unauthorized `verify_and_clear` proposals from non-`M4`/`MindsEye` proposers.
2. Verify `monolithic_debug_calls` remains `0` across all normal and escalation runs.
