---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid.build_scoped_spec_pyramid.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring.M3CTestAuthorPyramid.build_scoped_spec_pyramid

1. Verify single-section targets (`len(live_sec_ids) == 1`) return `upward_levels == 0` with zero `mix_batch` fan-out across unrelated spec chunks.
2. Verify multi-section targets (`len(live_sec_ids) >= 2`, including odd counts like `3`) execute `O(log N)` `UP` rounds carrying odd tail handles, followed by `DOWN` updates anchored on each section handle.
3. Verify `_UP_INSTRUCTION` and `_DOWN_INSTRUCTION` obey V6/B3 prompt canon with zero lossy-condensation directives and pass `assert_lexical_purity`.
