---
id: graph_model.pyramid_unified_five_module_mind.m3a_two_pass_ontology_pyramid.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.m3a_two_pass_ontology_pyramid

1. **Prompt Canon & Zero Placeholder Leaks:** Automated checks (`test_prompt_template_canon.py`) verify all `15` `mix_batch` instructions delegate to canonical `V6`/`B3`/`E4b` templates with `0` `"summary"` / `"summaries"` hits, `0` internal PlanPlan/pipeline jargon leaks, `0` `in_file: false` requests, and `0` concrete placeholder identifier examples copied into outputs.
2. **Anti-Duplicate & Non-Recursive Structural Gates:** Automated unit tests (`test_phase2_m3a_ontology.py`) verify: (a) `1:1` mapping for required top-level symbols (no duplicate `*_helper` mirrors), (b) any proposed `sub_node` matching an existing top-level `co-node` or enclosing `super_node` is converted into a dependency edge rather than duplicated or renamed into a composite symbol, (c) every planned callable carries a complete non-empty parameter signature matching its declared inputs, and (d) Pass-2 `merge_groups` deterministically prune all superseded nested `sub_nodes` from the final plan.
3. **Strict `RCG 1` PlanPlan Emission:** The emitted live PlanPlan tree generated from `M3A`'s settled plan passes `plan.sh check --strict` and `plan.sh hygiene --strict` with `0` errors and `0` warnings.
4. **Raw Intermediate-Artifact Inspection Gate (`Pass 1` & `Pass 2`):** On every live run, inspect raw `Pass 1` and `Pass 2` YAML generations (`vault/gen_cache.json`) alongside `stage_03_m3a_plan.json` to confirm: (a) zero copied prompt placeholder strings in `shared_interfaces`, (b) zero duplicate or recursive `co-node` re-declarations, (c) non-empty, accurate callable signatures on every leaf and composer, and (d) Pass-2 merge decisions faithfully reflected in the final node list.
