---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.annotate_slot_certainty_directive.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.reflective_call_graph.certainty.annotate_slot_certainty_directive

1. **Zero Double-Wrapping & Round-Trip Purity:** Annotate `ConcreteLabAssertionFailure` twice and call `format_certainty_annotated_statement`; assert `ann1 == ann2`, `strip_certainty_header(ann1) == raw`, `"[CERTAINTY |" not in ann1`, and `rcg_ee.assert_lexical_purity(ann1)` passes.
2. **Plain-English Interface Prefix Inference:** Assert `related_signature` and `related_contract` resolve to `source_kind="conode_contract"`, `M3ADiagnosis` resolves to `"Unverified note (rough hint only)"`, and `format_certainty_structured_header` preserves all 7 axes + `GAIN` + `ACTION`.
