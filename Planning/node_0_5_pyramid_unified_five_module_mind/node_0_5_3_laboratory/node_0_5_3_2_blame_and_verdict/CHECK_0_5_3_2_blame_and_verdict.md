---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict

1. **Zero-LLM Empirical Purity Gate:** Verify every `LabVerdict` and `VerdictAndBlameRouter` run enforces `m4_llm_calls == 0` with zero LLM backend invocations.
2. **Exception-Class Exclusion Gate:** Verify `exclude_exception_class_symbols` classifies AST `ClassDef` exception types (`_EXC_BASES`, `*Error`/`*Exception` empty/`pass`/docstring-only bodies), rejects `FunctionDef`/`AsyncFunctionDef`, and removes exception classes from behavioral helper verification queues, fault targets, and `StratifiedMaxSAT` retraction sets.
3. **Anti-Rubber-Stamp `structural-only` Gate:** Verify `classify_structural_vs_behavioral_tier` restricts `STRUCTURAL_OOP_PASS` (`behavioral_cases_executed == 0` and `not solver_proven` and `not is_exception_class`) to `structural_only=True`, `certainty_u` in `[0.45, 0.65]` (`< 0.70`), and `direct_weight=0.50`, while `behavioral_proven` earns `certainty_u >= 0.92` (`1.0` when `solver_proven` or shield-active) and `direct_weight=1.00`.
4. **Upstream-First Fault Localization & Shield Gate:** Verify `localize_failing_symbols` follows the 5-tier priority order and `select_repair_target_respecting_shield` never selects a node with `prior.passed is True` and (`certainty_u >= 0.99` or symbol unmentioned as `in <sym>` / `<sym>(` in failure report).
5. **Write-Before-Send & Sacred `Rung 0` Gate:** Verify `VerdictAndBlameRouter` writes `@rcg/lab/observation/*`, `@rcg/lab/proposal/*`, `@rcg/lab/blame/*`, `@rcg/lab/conflict/*`, and typed `blames_sub_node` / `depends_on` / `conflicts_with` edges into `[0_5_0]` at `DIRECT=1.00` (distinct from `M3A` `DIRECT=0.30`) before emitting a validated `RCGReferenceEnvelope` (`assert_reference_only_envelope`).
