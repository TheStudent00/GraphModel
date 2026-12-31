---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.rewrite_from_repair_report.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair.M3BTodoDepthPyramid.rewrite_from_repair_report

1. Verify `rewrite_from_repair_report` commits rewritten code, failure lessons, and `blames_sub_node` records to `[0_5_0]` BEFORE building the outbound `RCGReferenceEnvelope`.
2. Verify invalid rewrites (syntax errors, stub regressions, unbound names, scalar-return double-wrapping, or forbidden later-wave calls) are rejected cleanly.
3. Verify outbound `RCGReferenceEnvelope` passes `assert_reference_only_envelope` with zero raw code or traceback fields.
