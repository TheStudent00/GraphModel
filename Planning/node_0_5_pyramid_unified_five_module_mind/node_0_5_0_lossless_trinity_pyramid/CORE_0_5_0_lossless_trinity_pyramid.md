---
id: graph_model.pyramid_unified_five_module_mind.lossless_trinity_pyramid
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: lossless_trinity_pyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_lossless_trinity_pyramid/CORE_0_5_0_lossless_trinity_pyramid.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: unified_up_instruction
      designation: code (function)
      in_file: true
    - name: unified_down_instruction
      designation: code (function)
      in_file: true
    - name: format_templated_leaf_section
      designation: code (function)
      in_file: true
    - name: LosslessMultiBasisPyramid
      designation: code (class)
      in_file: true
    - name: LosslessTrinity
      designation: code (class)
      in_file: true
    - name: M1InputAnalysisModule
      designation: code (class)
      in_file: true
    - name: M2OperationsCoordinatingModule
      designation: code (class)
      in_file: true
---

# CORE 0_5_0 — lossless_trinity_pyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.lossless_trinity_pyramid
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- unified_up_instruction — code (function) *(has_core: false)*
- unified_down_instruction — code (function) *(has_core: false)*
- format_templated_leaf_section — code (function) *(has_core: false)*
- LosslessMultiBasisPyramid — code (class) *(has_core: false)*
- LosslessTrinity — code (class) *(has_core: false)*
- M1InputAnalysisModule — code (class) *(has_core: false)*
- M2OperationsCoordinatingModule — code (class) *(has_core: false)*

## definition

Core multi-basis 48-layer lossless KV Pyramid engine, canonical prompt-template source of truth, `M1` Input Analysis module, and `M2` Operations Coordinating module (`Research/pyramid_graph_model/lossless_trinity_pyramid.py`). Replaces ad-hoc paraphrased instructions and two-step latent shortcuts with the full `2d` (`Local Up`, `Global Up`, `Global Down`, `Local Down`) and `block_3d` / `directed_3d` (`T[i <- j]` with ResNet `z=0` skip) `Trinity` (`State` / `Context` / `Service`) architecture over RoPE-aligned 48-layer `past_key_values` (`attention_gain_v1`), anchored to the empirically proven `V6`, `B3`, and `E4b` prompt templates.

## canonical_prompt_templates_and_identities

1. **Single Source of Truth for `UP` (`V6`) and `DOWN` (`B3`):**
   - `unified_up_instruction` implements the empirically locked-in `V6` upward abstraction template: decants and abstracts provided sections into one dense higher-level technical brief preserving exact rules, cross-section couplings, constants, operators, and signatures with zero meta-openers, zero solution code, and zero `"summary"` / `"summarize"` wording.
   - `unified_down_instruction` implements the empirically locked-in `B3` unified downward update template: preserves every verified local rule, constant, operator, exception, signature, and backward-compatibility constraint in `SECTION TO UPDATE` while infusing details from `BROADER CONTEXT` that apply to, clarify, connect to, reprioritize, or conflict with it (leaving out unrelated components), explicitly marking `Conflict:` on any value discrepancy and letting concrete technical requirements crowd out narrative filler when space is tight.
   - Both templates carry the verbatim `E4b` `PRIOR NOTES & DEFINITIONS` anti-overwrite clause (`Relation to Prior Notes: agrees | conditional special case | contradiction` and `Needs Verification: none | <note_id> — <short reason>`).
2. **Templated Leaf Sections & Zero Jargon:**
   - `format_templated_leaf_section` frames each input leaf in clean plain English, prepending `--- PRIOR NOTES & DEFINITIONS ---` with the `E4b` anti-overwrite caveat when prior notes exist, and deduplicating already-prepended front-door blocks via `_merge_front_door_prior`.
   - Internal PlanPlan vocabulary (`super_node`, `sub_node`, `co-node`, `in_file`, `is_dense`) and latent-transport jargon never leak into 14B prompts.
3. **Canonical Module & Liaison Identities:**
   - `CANONICAL_MODULE_IDENTITIES` and `resolve_module_identity` expose the exact plain-English personas for all five modules (`input_analysis`, `operations_coordinating`, `code_implementation`, `laboratory`, `final_delivery`), three `local_depth=0` liaisons (`code_implementation_liaison`, `laboratory_liaison`, `final_delivery_liaison`), and sub-modules.

## m1_and_m2_trinity_flow

1. **`M1InputAnalysisModule` (`State` / `Context` / `Service` Trinity — Initial Active RCG Population):**
   - **Active RCG Write Contract:** `M1` does not merely pass a flat summary forward; it populates the initial **Central Active RCG Hub** (`[0_5_1]` + `[0_5_9]` + `[0_5_6]`) by registering named specification concepts, behavioral rules, scoped glossary definitions, isolated verbatim data artifacts (`@rcg/input_analysis/data/<name>`), live 48-layer `RCG 2` KV handles, and typed `RCGConnector` links (`sub_node_of`, `co_node_of`, `specifies`, `data_for`) in `ActiveRCGCircuit`.
   - **Rules-vs-Verbatim-Data Isolation:** Deterministically extracts inline structured fixtures (fenced JSON, JSONL, CSV, worked-example tables/blocks, and referenced external data file paths) into standalone `@rcg/input_analysis/data/<name>` RCG data nodes while keeping prose rules clean for the neural Pyramid, exposing exact raw rows directly to zero-LLM `M4` and by reference to `M3B`/`M3C`.
   - **Clean Concept & Glossary Extraction:** Extracts overview, required entry points, named specification concepts, and glossary definitions while strictly filtering out non-domain harness metadata keys (e.g., prompt-wrapper symbol lists or orchestration headers) and preserving multi-line colon-heading blocks intact rather than truncating definitions at a trailing header colon.
   - **Live `RCG 2` Glossary Encoding & Front-Door Scan:** Passes the active backend into `TwoRCGBridge.register_glossary_term` so `M1` glossary entries receive live 48-layer `RCG 2` latent handles immediately, then executes the `Trinity` Pyramid pass (`State` tracks active RCG concepts, matched nodes, and open items; `Context` holds matched prior RCG notes and glossary hits dormant until needed; `Service` runs full multi-basis `UP` -> `DOWN` digestion over untruncated specification sections with 7-axis certainty annotation).
2. **`M2OperationsCoordinatingModule` (`State` / `Context` / `Service` Trinity — Active RCG State & Liaison Dispatch):**
   - **Active RCG Read/Write Contract:** `M2` reads live **Central Active RCG Hub** state (open nodes, certainty levels, unresolved `M3B-vs-M3C` conflicts, and typed dependency connectors in `ActiveRCGCircuit`) instead of blindly iterating over a detached Python list, and writes updated scheduling state and budget telemetry back into the RCG.
   - **Three Dedicated `local_depth=0` Liaisons:** Runs `local_depth=0` coordination and selective `Global-Up` / `Global-Down` RCG subgraph handoffs through all three dedicated single-step liaisons — `code_implementation_liaison` (for `M3`), `laboratory_liaison` (for `M4`), and `final_delivery_liaison` (for `M5`) — attaching `ChronologyInertGate` ($g=0.0$) resource budgets and routing focused RCG slices without leaking `"summary"` phrasing into delivery directives.

## co_node_boundaries

- **Upstream Premises:** Raw task specification and optional prior `RCG 1` / `RCG 2` state supplied by `five_module_pyramid_mind` (`[0_5_8]`).
- **Co-Nodes:** Populates and reads from the **Central Active RCG Hub** (`two_rcg_bridge` `[0_5_1]`, `rcg_connectors_and_active_circuit` `[0_5_9]`, and `rcg_input_certainty` `[0_5_6]`); exports `unified_up_instruction` and `unified_down_instruction` as the canonical prompt contract imported by `m3a_two_pass_ontology_pyramid` (`[0_5_2]`), `m3b_todo_depth_pyramid` (`[0_5_3]`), and `m3c_test_author_pyramid` (`[0_5_4]`).
- **Downstream Dependents:** Populates the live RCG nodes, typed `M1` connectors, isolated data artifacts, and `M2` liaison subgraph dispatches consumed by `M3A`, `M3B`, `M3C`, `M4`, and `M5`.

## design

```yaml
inline:
  unified_up_instruction:
    description: unified_up_instruction (code (function)) defined inside lossless_trinity_pyramid.
  unified_down_instruction:
    description: unified_down_instruction (code (function)) defined inside lossless_trinity_pyramid.
  format_templated_leaf_section:
    description: format_templated_leaf_section (code (function)) defined inside lossless_trinity_pyramid.
  LosslessMultiBasisPyramid:
    description: LosslessMultiBasisPyramid (code (class)) defined inside lossless_trinity_pyramid.
  LosslessTrinity:
    description: LosslessTrinity (code (class)) defined inside lossless_trinity_pyramid.
  M1InputAnalysisModule:
    description: M1InputAnalysisModule (code (class)) defined inside lossless_trinity_pyramid.
  M2OperationsCoordinatingModule:
    description: M2OperationsCoordinatingModule (code (class)) defined inside lossless_trinity_pyramid.
```
