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
    - name: build_way_up_context_slots
      designation: code (method)
      has_core: false
    - name: unfold_todo_depth_way_down
      designation: code (method)
      has_core: false
    - name: simplify_compound_lines_on_escalation
      designation: code (method)
      has_core: false
    - name: run_repair_report_3d_pyramid
      designation: code (method)
      has_core: false
    - name: rewrite_from_repair_report
      designation: code (method)
      has_core: false
    - name: sanitize_generated_code
      designation: code (function)
      has_core: false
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

- build_way_up_context_slots — code (method) *(has_core: false)*
- unfold_todo_depth_way_down — code (method) *(has_core: false)*
- simplify_compound_lines_on_escalation — code (method) *(has_core: false)*
- run_repair_report_3d_pyramid — code (method) *(has_core: false)*
- rewrite_from_repair_report — code (method) *(has_core: false)*
- sanitize_generated_code — code (function) *(has_core: false)*

## definition

Symmetry-matched `M3B` (`node_implementation`) Code Builder, On-Escalation Semantic Compound-Line Simplifier, and AST-Block Repair Report 3D Pyramid (`Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py`; compat `m3b_todo_depth_pyramid.py`). Wired into `[0_5_0]`, it queries `ActiveRCGCircuit` for 7-axis certainty-weighted `Way UP` context infusion and `Way DOWN` `ToDo`-depth unfolding, keeps Round-0 Python clean and idiomatic, escalates failures through the specialized compound-line simplifier and AST-block 3D Repair Report Pyramid into coherent whole-`node` rewrites, and writes implementations and failure lessons back into the Active `RCG`.

## contracts_and_invariants

1. **Strict Reference-Only Active `RCG` Hub Contract (`Dereference-on-Read` & `Write-Before-Send`):**
   - Receives strictly an `RCGReferenceEnvelope` (validated by `assert_reference_only_envelope`) from `M2`'s `implementation_liaison` (`[0_5_4_1_1]`) pointing to the target node and connected spec/data/prior/conflict/blame/failure `@rcg/...` refs; dereferences in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) to obtain live 48-layer `RCG 2` KV handles, `1`-hop `co-node` neighborhoods, `[0_5_0_2]` propagated `circuit.received_context`, solver witnesses, `NegativeConstraint`s, and `[0_5_0_3]` 7-signal certainty `4D` KV `attention_gain_v1` weights (zero raw-dict bypass).
   - Writes synthesized code, on-escalation simplified statements, Repair Report findings, and failure lessons directly into `[0_5_0]` before returning strictly `@rcg/...` references via `RCGReferenceEnvelope`.
2. **Symmetry-Matched `Way UP -> Way DOWN` Code Synthesis:** `Way UP` pairs `Section 0` (target node contract and `1`-hop `co-node` signatures/interfaces) against 7-axis-certainty-annotated context slots (`1`-hop stubs, stdlib idioms, `M1` verbatim data artifacts, `M4` worked examples/counterexamples, `CallableProfile` signatures, `NegativeConstraint`s, advisory `M3A` diagnoses), amplifying fresh in-scope facts via `4D` `attention_gain_v1` while damping out-of-scope or stale priors. `Way DOWN` unfolds `ToDo` indentation depths via isolated single-slot AST splicing.
3. **Strict Single-Helper Scoping & Flat Return-Shape Fidelity:** Every leaf helper `sub_node` implements strictly its own narrow responsibility matching its exact signature and exact flat scalar, tuple, list, dict, or object return shape (no double-wrapping), never absorbing `co-node` helpers or re-implementing the enclosing `super_node` loop.
4. **Plain-English Prompts & Positive Import Hygiene:** All 14B prompts use plain everyday English (`0` internal `PlanPlan` jargon, `0` `"summary"`/`"summarize"`) with positive standard-library import guidance that avoids priming unwanted future-annotation pragmas, while `sanitize_generated_code` deterministically strips any future-annotation import before saving.
5. **Meet-in-the-Middle On-Escalation Semantic Compound-Line Simplifier:** Unconditional mechanical `atomic_line_normalizer` (`_step_k`/`_cond_k`/`_wcond_k`) passes are retired from Round-0 saved code so clean, idiomatic Python is emitted on Round 0. A small specialized LLM compound-line simplifier activates **only on escalation** (when Round-0 debugging fails or AST density detects dense/golfed compound lines) to unpack compound expressions into semantically named simple lines.
6. **AST-Block Repair Report 3D Pyramid & Whole-`node` Rewrite:**
   - **Missing-Symbol Short-Circuit:** Resolves simple missing-symbol or symbol-name mismatches directly before 3D escalation.
   - **AST-Body Block Grouping:** Scopes 2D row headers strictly to the target callable's own AST body (excluding already-verified preamble classes) and groups body statements into logical AST blocks preserving `100%` line coverage (`~8`–`10x` fewer `mix_batch` calls).
   - **Canonical `V6`/`B3`/`E4b` Mix Instructions & Blame Distinction:** Routes all 3D `mix_batch` ops through canonical `V6` (`UP`) and `B3` (`DOWN`) + `Conflict:` / `PRIOR NOTES & DEFINITIONS` phrasing. Distinguishes local defects from defects inside an invoked `sub_node` helper, writing implicated `sub_node` blame records into the Active `RCG` and returning strictly `@rcg/...` refs.

## superseded_legacy_modules

- **`atomic_line_normalizer.py` & `rcg_line_relational_graph.py` (Superseded):** The unconditional Round-0 mechanical A-Normal Form rewriter (`_step_k` / `_cond_k` / `_wcond_k` temporary expansion) and line-by-line `NO-OP` delta patch grid are retired from the active runtime path, superseded here by `simplify_compound_lines_on_escalation` + logical AST-block `run_repair_report_3d_pyramid` -> coherent `rewrite_from_repair_report`.

## co_node_boundaries

- **Upstream Premises:** `RCGReferenceEnvelope` dispatches from `implementation_liaison` (`[0_5_4_1_1]`), dereferenced via `[0_5_0_0]` + `[0_5_0_2]` + `[0_5_0_3]`.
- **Co-Nodes:** Supplies candidate implementations checked against `m3c_test_authoring` (`[0_5_4_2_2]`) and `m4_laboratory_verification` (`[0_5_4_3]`).
- **Downstream Dependents:** Writes synthesized implementations, failure lessons, and repair traces back into `[0_5_0]`.

## design

```yaml
inline:
  build_way_up_context_slots:
    designation: code (method)
    description: "Assembles 7-axis certainty-annotated Way UP context slots from dereferenced ActiveRCGCircuit neighborhoods and received_context."
  unfold_todo_depth_way_down:
    designation: code (method)
    description: "Unfolds ToDo indentation depths via isolated single-slot AST splicing into clean Round-0 Python."
  simplify_compound_lines_on_escalation:
    designation: code (method)
    description: "Dormant on passing Round-0 code; activates on escalation/dense lines to unpack compound expressions into semantically named simple lines."
  run_repair_report_3d_pyramid:
    designation: code (method)
    description: "Short-circuits missing-symbol mismatches, groups target callable AST body into logical blocks (100% line coverage), and localizes local vs. sub_node defects."
  rewrite_from_repair_report:
    designation: code (method)
    description: "Synthesizes a coherent whole-node rewrite from the Repair Report and commits failure lessons plus blame cues into the Active RCG."
  sanitize_generated_code:
    designation: code (function)
    description: "Deterministically strips unwanted future-annotation imports and validates clean syntactic output before saving."
```

Phase B target: `Research/pyramid_graph_model/mind/m3/m3b_code_building_and_repair.py` (compat: `Research/pyramid_graph_model/m3b_todo_depth_pyramid.py`).
