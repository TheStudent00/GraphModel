---
id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: m3b_code_building_and_repair
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_4_five_module_mind/node_0_5_4_2_m3_code_implementation/node_0_5_4_2_1_m3b_code_building_and_repair/CORE_0_5_4_2_1_m3b_code_building_and_repair.md
super_node:
    name: m3_code_implementation
    path: ../CORE_0_5_4_2_m3_code_implementation.md
sub_nodes:
    - name: M3BTodoDepthPyramid
      path: node_0_5_4_2_1_0_M3BTodoDepthPyramid/CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md
    - name: sanitize_generated_code
      path: node_0_5_4_2_1_1_sanitize_generated_code/CORE_0_5_4_2_1_1_sanitize_generated_code.md
    - name: group_target_body_ast_blocks
      path: node_0_5_4_2_1_2_group_target_body_ast_blocks/CORE_0_5_4_2_1_2_group_target_body_ast_blocks.md
    - name: detect_missing_symbol_short_circuit
      path: node_0_5_4_2_1_3_detect_missing_symbol_short_circuit/CORE_0_5_4_2_1_3_detect_missing_symbol_short_circuit.md
---

# CORE 0_5_4_2_1 — m3b_code_building_and_repair

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3b_code_building_and_repair
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [m3_code_implementation](../CORE_0_5_4_2_m3_code_implementation.md)

## sub_nodes

- [M3BTodoDepthPyramid](node_0_5_4_2_1_0_M3BTodoDepthPyramid/CORE_0_5_4_2_1_0_M3BTodoDepthPyramid.md) — Symmetry-matched `M3B` synthesis and repair engine class (`M3BTodoDepthPyramid`).
- [sanitize_generated_code](node_0_5_4_2_1_1_sanitize_generated_code/CORE_0_5_4_2_1_1_sanitize_generated_code.md) — Deterministic post-generation Python sanitizer (`sanitize_generated_code`, unifying `_strip_code_fences`, `_strip_instruction_echo_lines`, `_prune_redefined_dependencies`, `_unwrap_method_from_owner_class`, `sync_todo_return_placeholders`, and `_restore_locked_def_header`).
- [group_target_body_ast_blocks](node_0_5_4_2_1_2_group_target_body_ast_blocks/CORE_0_5_4_2_1_2_group_target_body_ast_blocks.md) — Deterministic Turn-10 AST-body block splitter for `M3B`'s 3D Repair Report Pyramid (`group_target_body_ast_blocks`).
- [detect_missing_symbol_short_circuit](node_0_5_4_2_1_3_detect_missing_symbol_short_circuit/CORE_0_5_4_2_1_3_detect_missing_symbol_short_circuit.md) — Deterministic Turn-10 fast-path detector (`detect_missing_symbol_short_circuit`) invoked at the front of `run_repair_report_3d_pyramid`.

## definition

Symmetry-matched `M3B` (`node_implementation`) Code Builder, On-Escalation Semantic Compound-Line Simplifier, and AST-Block Repair Report 3D Pyramid (`Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py`; compat `m3b_todo_depth_pyramid.py`). Wired into `[0_5_0]`, it queries `ActiveRCGCircuit` for 7-axis certainty-weighted `Way UP` context infusion and `Way DOWN` `ToDo`-depth unfolding, emits clean idiomatic Round-0 Python, activates `simplify_compound_lines_on_escalation` only on escalation or dense one-liners, short-circuits missing-symbol errors before 3D escalation, groups target callable AST bodies into logical blocks (`100%` line coverage, `~8`–`10x` speedup), synthesizes coherent whole-`node` rewrites, and commits implementations and failure lessons back into the Active `Reflective Call Graph`.

## contracts_and_invariants

1. **Strict Reference-Only Active `RCG` Hub Contract (`Dereference-on-Read` & `Write-Before-Send`):**
   - Receives strictly an `RCGReferenceEnvelope` (validated by `assert_reference_only_envelope`) from `M2`'s `implementation_liaison` (`[0_5_4_1_1]`) pointing to the target node (`@rcg/plan/<nid>`) and connected spec/data/prior/conflict/blame/failure `@rcg/...` refs; dereferences in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) to obtain live 48-layer `RCG 2` KV handles, `1`-hop `co-node` neighborhoods, `[0_5_0_2]` propagated `circuit.received_context`, solver witnesses, `NegativeConstraint`s, and `[0_5_0_3]` 7-signal certainty `4D` KV `attention_gain_v1` weights.
   - Writes synthesized code (`@rcg/code/node/<slug>`), on-escalation simplified statements, Repair Report findings, implicated `sub_node` blame records, and failure lessons directly into `[0_5_0]` before returning strictly `@rcg/...` references via `RCGReferenceEnvelope` (including `@rcg/code/node/<slug>` and `@rcg/plan/<nid>` back to `M3A` for in-place `PlanPlan` node ratification).
2. **Open-Form Coding Authority & Ratified Lower-Wave Interface Consumption:** Wherever `M3A` did not explicitly lock a signature (`prompt_locked_signature`), `M3B` acts as the coding authority on open object/data form (class layout, constructor signature, instance fields, method signatures, and return shape), emits `@rcg/code/node/<slug>` back to `M3A` via strict `RCGReferenceEnvelope` for `PlanPlan` node ratification, and consumes ratified lower-wave `PlanPlan` node interfaces (`oop_owner_class`, `init_signature`, `self_fields`, `method_signatures`, `return_shape`) rather than bare empty class stubs.
3. **Symmetry-Matched `Way UP -> Way DOWN` Code Synthesis:** `Way UP` pairs `Section 0` (target node contract and `1`-hop ratified `co-node` signatures/interfaces) against 7-axis-certainty-annotated context slots, amplifying fresh in-scope facts via `4D` `attention_gain_v1` while damping out-of-scope or stale priors. `Way DOWN` unfolds `ToDo` indentation depths via isolated single-slot AST splicing.
4. **Strict Single-Helper Scoping & Flat Return-Shape Fidelity:** Every leaf helper `sub_node` implements strictly its own narrow responsibility matching its exact signature and exact flat scalar, tuple, list, dict, or object return shape (no double-wrapping), never absorbing `co-node` helpers or re-implementing the enclosing `super_node` loop.
5. **Plain-English Prompts & Positive Import Hygiene:** All 14B prompts use plain everyday English (`0` internal `PlanPlan` jargon, `0` forbidden condensation words) with positive standard-library import guidance that avoids priming unwanted future-annotation pragmas, while `sanitize_generated_code` strips any future-annotation import.
6. **Meet-in-the-Middle On-Escalation Semantic Compound-Line Simplifier:** Unconditional mechanical `atomic_line_normalizer` (`_step_k`/`_cond_k`/`_wcond_k`) passes are retired from Round-0 saved code so clean, idiomatic Python is emitted on Round 0. `simplify_compound_lines_on_escalation` activates **only on escalation** (when Round-0 fails or AST density detects dense/golfed compound lines).
7. **Turn-10 AST-Block Repair Report 3D Pyramid & Whole-`node` Rewrite:**
   - `detect_missing_symbol_short_circuit` resolves simple missing-symbol mismatches directly before 3D escalation.
   - `group_target_body_ast_blocks` scopes 2D row headers strictly to the target callable's own AST body (excluding verified preamble classes) with `100%` line coverage (`~8`–`10x` fewer `mix_batch` calls).
   - All 3D `mix_batch` ops obey canonical `V6`/`B3`/`E4b` phrasing and distinguish local defects from defects inside an invoked `sub_node` helper.

## superseded_legacy_modules

- **`atomic_line_normalizer.py` & `rcg_line_relational_graph.py` (Superseded):** The unconditional Round-0 mechanical A-Normal Form rewriter (`_step_k` / `_cond_k` / `_wcond_k` temporary expansion) and line-by-line `NO-OP` delta patch grid are retired from the active runtime path, superseded here by `simplify_compound_lines_on_escalation` + logical AST-block `run_repair_report_3d_pyramid` -> coherent `rewrite_from_repair_report`.

## co_node_boundaries

- **Upstream Premises:** `RCGReferenceEnvelope` dispatches from `implementation_liaison` (`[0_5_4_1_1]`), dereferenced via `[0_5_0_0]` + `[0_5_0_2]` + `[0_5_0_3]`.
- **Co-Nodes:** Supplies candidate implementations checked against `m3c_test_authoring` (`[0_5_4_2_2]`) and `m4_laboratory_verification` (`[0_5_4_3]`).
- **Downstream Dependents:** Writes synthesized implementations, failure lessons, and repair traces back into `[0_5_0]`.

## design

```yaml
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3a_architecture_planning
    name: m3a_architecture_planning
    contract: "Supplies settled signatures and ratified lower-wave PlanPlan interfaces in [0_5_0], and ratifies @rcg/code/node/<slug> back onto @rcg/plan/<nid>."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m3_code_implementation.m3c_test_authoring
    name: m3c_test_authoring
    contract: "Co-node authoring behavioral IO_CASES and raising CONFLICT_FLAGGED_M3B_VS_M3C on disputed expectations."
sub_nodes:
  - M3BTodoDepthPyramid
  - sanitize_generated_code
  - group_target_body_ast_blocks
  - detect_missing_symbol_short_circuit
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py` (compat: `Research/pyramid_graph_model/m3b_todo_depth_pyramid.py`).
