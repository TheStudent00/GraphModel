---
id: graph_model.pyramid_unified_five_module_mind.m3b_todo_depth_pyramid
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: m3b_todo_depth_pyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_3_m3b_todo_depth_pyramid/CORE_0_5_3_m3b_todo_depth_pyramid.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: build_way_up_context_slots
      designation: code (method)
      in_file: true
    - name: unfold_todo_depth_way_down
      designation: code (method)
      in_file: true
    - name: simplify_compound_lines_on_escalation
      designation: code (method)
      in_file: true
    - name: run_repair_report_3d_pyramid
      designation: code (method)
      in_file: true
    - name: rewrite_from_repair_report
      designation: code (method)
      in_file: true
    - name: sanitize_generated_code
      designation: code (function)
      in_file: true
---

# CORE 0_5_3 — m3b_todo_depth_pyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.m3b_todo_depth_pyramid
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- build_way_up_context_slots — code (method) *(has_core: false)*
- unfold_todo_depth_way_down — code (method) *(has_core: false)*
- simplify_compound_lines_on_escalation — code (method) *(has_core: false)*
- run_repair_report_3d_pyramid — code (method) *(has_core: false)*
- rewrite_from_repair_report — code (method) *(has_core: false)*
- sanitize_generated_code — code (function) *(has_core: false)*

## definition

Symmetry-matched `M3B` (`node_implementation`) Code Builder, On-Escalation Semantic Compound-Line Simplifier, and AST-Block Repair Report 3D Pyramid (`Research/pyramid_graph_model/m3b_todo_depth_pyramid.py`). Wired directly into the Central Active RCG Hub (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`), it queries `ActiveRCGCircuit` for 7-axis certainty-weighted `Way UP` context infusion and `Way DOWN` `ToDo`-depth unfolding, synthesizes focused Python callables from settled `M3A` specifications keeping Round-0 saved code clean and idiomatic, escalates unresolved behavioral failures through an optional semantic compound-line simplifier and an AST-block 3D Repair Report Pyramid into a coherent whole-`node` rewrite, and writes verified implementations, failure lessons, and repair traces back into the Active RCG.

## contracts_and_invariants

1. **Strict Reference-Only Active RCG Hub Contract (`Dereference-on-Read` & `Write-Before-Send`):**
   - **Reference-Only Dispatch & `O(1)` Dereference (`TwoRCGBridge.dereference_rcg_refs`):** `M3B` receives strictly an `RCGReferenceEnvelope` (validated by `assert_reference_only_envelope`; carrying `sender_ref`/`sender_module`, `receiver_ref`/`receiver_module`, `target_ref`, `ref_ids`, `relation`/`intent`, and optional `control_ref` — never raw copied prose, code/test strings, failure tracebacks, or ad-hoc side-channel payload dicts) from `M2`'s `code_implementation_liaison` pointing to the target `node` and connected spec/data/prior/conflict/blame/failure `@rcg/...` refs. It dereferences those refs in `O(1)` in memory via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_1]`) to obtain live 48-layer `RCG 2` KV handles, `1`-hop `co-node` neighborhoods, `[0_5_9]` propagated `circuit.received_context`, solver witnesses, `NegativeConstraint`s, and `[0_5_6]` 7-signal certainty `4D` KV `attention_gain_v1` weights (zero raw-dict bypass).
   - **Write-Before-Send into Active RCG:** Before returning, `M3B` writes synthesized code, on-escalation simplified statements, Repair Report findings, and failure lessons (with typed `RCGConnector` edges, certainty metadata, and live KV handles) directly into the Central Active RCG Hub (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`), then returns strictly `@rcg/...` references via `RCGReferenceEnvelope` so `downstream_dependents` and subsequent repair rounds consume live RCG state.
2. **Symmetry-Matched `Way UP -> Way DOWN` Code Synthesis:** `Way UP` pairs `Section 0` (target `node` contract and `1`-hop `co-node` signatures/interfaces) against 7-axis-certainty-annotated context slots retrieved from `ActiveRCGCircuit` (`1`-hop stubs, stdlib idioms, `M1` isolated verbatim data artifacts, `M4` worked examples and counterexamples, `CallableProfile` signatures, `NegativeConstraint`s, and advisory `M3A` diagnoses), amplifying fresh in-scope facts via 4D `attention_gain_v1` while damping out-of-scope or stale priors. `Way DOWN` unfolds `ToDo` indentation depths via isolated single-slot AST splicing.
3. **Strict Single-Helper Scoping & Flat Return-Shape Fidelity:** Every leaf helper `sub_node` implements strictly its own narrow responsibility matching its exact signature and exact flat scalar, tuple, list, dict, or object return shape (no double-wrapping). Leaf helpers must never absorb `co-node` helpers or re-implement the enclosing `super_node` pipeline/loop.
4. **Plain-English Prompts & Positive Import Hygiene:** All 14B-facing prompts use plain everyday English with zero internal PlanPlan jargon and zero `"summary"`/`"summarize"`. Prompts specify positive standard-library import guidance without negative phrasing that primes unwanted future-annotation pragmas, while `sanitize_generated_code` deterministically strips any future-annotation import before saving.
5. **Meet-in-the-Middle On-Escalation Semantic Compound-Line Simplifier:** Retire unconditional mechanical `atomic_line_normalizer` (`_step_k`/`_cond_k`/`_wcond_k`) passes from Round-0 saved code so clean, idiomatic Python is emitted on Round 0. Activate a small specialized LLM compound-line simplifier role **only on escalation** (when Round-0 debugging fails or AST density detects dense/golfed compound lines) to break compound lines into semantically named, readable simple lines, preventing code-golfing and exposing failing sub-expressions cleanly without mechanical temporary-variable clutter.
6. **AST-Block Repair Report 3D Pyramid & Whole-`node` Rewrite:**
   - **Missing-Symbol Short-Circuit:** Resolve simple missing-symbol or symbol-name mismatches directly before escalating into the 3D Repair Report Pyramid.
   - **AST-Body Block Grouping:** Scope 2D row headers strictly to the target callable's own AST body (never scanning already-verified preamble classes) and group body statements into logical AST blocks preserving `100%` line coverage (~8–10x fewer `mix_batch` calls than raw line-by-line grids).
   - **Canonical `V6`/`B3`/`E4b` Mix Instructions & Blame Distinction:** Route all 3D `mix_batch` ops through canonical `V6` (`UP`) and `B3` (`DOWN`) + `Conflict:` / `PRIOR NOTES & DEFINITIONS` anti-overwrite phrasing. Both the Repair Report and coherent whole-`node` rewriter explicitly distinguish local defects from defects inside an invoked `sub_node` helper, writing implicated `sub_node` blame records directly into the Active RCG and returning strictly `@rcg/...` references via `RCGReferenceEnvelope` for targeted `M4`/`M2` routing.

## design

```yaml
inline:
  build_way_up_context_slots:
    description: build_way_up_context_slots (code (method)) defined inside m3b_todo_depth_pyramid.
  unfold_todo_depth_way_down:
    description: unfold_todo_depth_way_down (code (method)) defined inside m3b_todo_depth_pyramid.
  simplify_compound_lines_on_escalation:
    description: simplify_compound_lines_on_escalation (code (method)) defined inside m3b_todo_depth_pyramid.
  run_repair_report_3d_pyramid:
    description: run_repair_report_3d_pyramid (code (method)) defined inside m3b_todo_depth_pyramid.
  rewrite_from_repair_report:
    description: rewrite_from_repair_report (code (method)) defined inside m3b_todo_depth_pyramid.
  sanitize_generated_code:
    description: sanitize_generated_code (code (function)) defined inside m3b_todo_depth_pyramid.
```
