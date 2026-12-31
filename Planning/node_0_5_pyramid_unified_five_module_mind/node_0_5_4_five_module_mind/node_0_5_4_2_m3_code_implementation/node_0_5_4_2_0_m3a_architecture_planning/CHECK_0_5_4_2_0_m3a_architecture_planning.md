---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning

1. **Prompt Canon & Zero Placeholder Leaks:** Automated checks (`test_prompt_template_canon.py`) verify all `15` `mix_batch` instructions delegate to canonical `V6`/`B3`/`E4b` templates with `0` `"summary"` / `"summaries"` hits, `0` internal `PlanPlan`/pipeline jargon leaks, `0` `has_core`/`in_file` requests, and `0` concrete placeholder identifier examples copied into outputs.
2. **Anti-Duplicate, Non-Recursive & Active `RCG` Connector Gates:** Automated unit tests (`test_phase2_m3a_ontology.py`) verify: (a) `1:1` mapping for required top-level symbols, (b) matching proposed `sub_node` -> `co-node`/`super_node` collapses to a typed `depends_on` `RCGConnector` edge in `ActiveRCGCircuit`, (c) complete non-empty parameter signatures, (d) Pass-2 `merge_groups` prune superseded `sub_nodes` from both plan and `ActiveRCGCircuit`, and (e) `M3A` consumes propagated `circuit.received_context`.
3. **Strict `RCG 1` `PlanPlan` Emission:** Emitted live `PlanPlan` trees pass `plan.sh check --strict` and `plan.sh hygiene --strict` with `0` errors and `0` warnings.
4. **Raw Intermediate-Artifact Inspection Gate (`Pass 1` & `Pass 2`):** Inspect raw `Pass 1` and `Pass 2` YAML (`vault/gen_cache.json`), `stage_03_m3a_plan.json`, and `ActiveRCGCircuit` edges to confirm zero copied placeholders, zero duplicate/recursive `co-node` re-declarations, complete signatures, and accurate merge pruning.
5. **Strict Reference-Only `RCGReferenceEnvelope` Compliance Gate:** Verify every inbound `implementation_liaison` dispatch and outbound `M3A` reply passes `assert_reference_only_envelope` after `O(1)` dereferencing and Write-Before-Send.
