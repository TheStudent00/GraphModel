---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.MultiAxisInputCertainty.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.MultiAxisInputCertainty

1. **21-Field Schema & Default Compatibility:** Instantiate `MultiAxisInputCertainty` with all 21 fields and with only the 13 positional fields; assert `len(dataclasses.fields(MultiAxisInputCertainty)) == 21` and verify defaults (`scope_u == 1.0`, `scope_tier == "VERIFIED_LOCAL_SCOPE"`, `coverage_u == 1.0`, `coverage_tier == "EXACT_WITNESS_BOUNDARY"`, `polarity_val == 1.0`, `polarity_tier == "CONSTRUCTIVE_PRESCRIPTION"`, `freshness_u == 1.0`, `freshness_tier == "FRESH_CURRENT_EPOCH"`).
2. **JSON Serialization & Context Header Injection:** Verify `dataclasses.asdict(cert)` round-trips cleanly into `TwoRCGBridge.build_active_rcg2_context()['headers'][0]['multi_axis_certainty']` with zero prose leakage.
