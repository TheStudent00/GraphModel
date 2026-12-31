---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.LabVerdict.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.LabVerdict

1. Verify `LabVerdict` defines all 21 dataclass fields (`node_id` through `outbound_envelope`) with isolated `field(default_factory=...)` containers for all lists and dicts.
2. Verify constructing `LabVerdict` with `m4_llm_calls != 0` raises `ValueError`.
3. Verify constructing `LabVerdict` with `certainty_tier == "structural_only"` and `certainty_u >= 0.70` raises `ValueError`.
4. Verify `verdict_rcg_ref` and every entry in `implicated_subnode_refs`, when non-empty, start with `@rcg/` and pass `assert_reference_only_envelope` when `outbound_envelope` is attached.
5. Verify `to_dict()` returns a plain JSON-serializable dictionary preserving `m4_llm_calls == 0` and all tier/certainty/conflict metadata.
