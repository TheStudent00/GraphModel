---
id: graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.BehavioralVerificationResult.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.code_runner.BehavioralVerificationResult

1. Verify `BehavioralVerificationResult` is decorated with `@dataclass`, exposes all 17 specified fields with isolated defaults, defaults `llm_calls=0` and `structural_only=False`, and implements `to_dict() -> Dict[str, Any]`.
2. Verify `to_dict()` emits `extracted_witnesses` via `to_witness_dict()`, preserves `structural_only`, and serializes `conflict_reports` as `List[Dict[str, Any]]`.
