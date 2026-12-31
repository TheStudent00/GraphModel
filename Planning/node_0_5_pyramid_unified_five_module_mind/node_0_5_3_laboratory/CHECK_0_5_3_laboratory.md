---
id: graph_model.pyramid_unified_five_module_mind.laboratory.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory

1. Static AST and runtime telemetry verify `m4_llm_calls == 0` and `m3_calls == 0` across all `laboratory` modules and folder-backed sub-nodes (`[0_5_3_0]`..`[0_5_3_2]`).
2. Every node under `node_0_5_3_laboratory/` is folder-backed (`29` nodes total, zero `has_core: false`, zero `inline:`) and passes strict PlanPlan schema, hygiene, and canonical `Reflective Call Graph` checks with `0` errors and `0` warnings.
3. No syntax-only check is rubber-stamped as behavioral certainty (`structural_only=True` stays strictly `<0.70`), exception classes are excluded from behavioral helper queues, mechanical solver dispatch requires `>= 2` worked examples without unconditional Round-0 `_step_k` injection, and `sub_node`-implicated failures emit typed `blames_sub_node` connectors plus strictly `@rcg/...` references via `RCGReferenceEnvelope`.
