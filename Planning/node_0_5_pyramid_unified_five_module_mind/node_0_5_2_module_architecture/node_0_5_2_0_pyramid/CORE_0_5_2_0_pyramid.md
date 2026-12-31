---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: pyramid
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/CORE_0_5_2_0_pyramid.md
super_node:
    name: module_architecture
    path: ../CORE_0_5_2_module_architecture.md
sub_nodes:
    - name: unified_up_instruction
      designation: code (function)
      has_core: false
    - name: unified_down_instruction
      designation: code (function)
      has_core: false
    - name: format_templated_leaf_section
      designation: code (function)
      has_core: false
    - name: LosslessMultiBasisPyramid
      designation: code (class)
      has_core: false
---

# CORE 0_5_2_0 — pyramid

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [module_architecture](../CORE_0_5_2_module_architecture.md)

## sub_nodes

- unified_up_instruction — code (function) *(has_core: false)*
- unified_down_instruction — code (function) *(has_core: false)*
- format_templated_leaf_section — code (function) *(has_core: false)*
- LosslessMultiBasisPyramid — code (class) *(has_core: false)*

## definition

Core multi-basis 48-layer lossless KV Pyramid engine and canonical prompt-template source of truth (`Research/pyramid_graph_model/module_arch/pyramid.py`; compat `lossless_trinity_pyramid.py`). Executes `2d` (`Local Up`, `Global Up`, `Global Down`, `Local Down`) and `block_3d` / `directed_3d` (`T[i <- j]` with ResNet `z=0` skip) over RoPE-aligned 48-layer `past_key_values` (`attention_gain_v1`), anchored to the verbatim `V6`, `B3`, and `E4b` plain-English prompt templates and `CANONICAL_MODULE_IDENTITIES`.

## canonical_prompt_templates_and_identities

1. **Single Source of Truth for `UP` (`V6`) and `DOWN` (`B3`):**
   - `unified_up_instruction` implements the locked `V6` upward abstraction template: decants provided sections into one dense higher-level technical brief preserving exact rules, cross-section couplings, constants, operators, and signatures with zero meta-openers, zero solution code, and zero `"summary"` / `"summarize"` wording.
   - `unified_down_instruction` implements the locked `B3` unified downward update template: preserves every verified local rule, constant, operator, exception, signature, and backward-compatibility constraint in `SECTION TO UPDATE` while infusing details from `BROADER CONTEXT` that apply to, clarify, connect to, reprioritize, or conflict with it (leaving out unrelated components), explicitly marking `Conflict:` on any value discrepancy.
   - Both templates carry the verbatim `E4b` `PRIOR NOTES & DEFINITIONS` anti-overwrite clause (`Relation to Prior Notes: agrees | conditional special case | contradiction` and `Needs Verification: none | <note_id> — <short reason>`).
2. **Templated Leaf Sections & Zero Jargon:**
   - `format_templated_leaf_section` frames each input leaf in clean plain English, prepending `--- PRIOR NOTES & DEFINITIONS ---` when prior notes exist and deduplicating already-prepended front-door blocks via `_merge_front_door_prior`.
   - Internal `PlanPlan` vocabulary (`super_node`, `sub_node`, `co-node`, `has_core`, `is_dense`) and latent-transport jargon never leak into 14B prompts.
3. **Canonical Module & Liaison Identities:**
   - `CANONICAL_MODULE_IDENTITIES` and `resolve_module_identity` expose the exact plain-English personas for all five modules (`input_analysis`, `operations_coordinating`, `code_implementation`, `laboratory`, `final_delivery`), three `local_depth=0` liaisons (`code_implementation_liaison`, `laboratory_liaison`, `final_delivery_liaison`), and sub-modules.

## co_node_boundaries

- **Upstream Premises:** 48-layer KV vault handles and `4D` `attention_gain_v1` weights from `[0_5_0]` (`reflective_call_graph`).
- **Co-Nodes:** Imported by `core` (`[0_5_2_1]`), `trinity` (`[0_5_2_2]`), `m1_input_analysis` (`[0_5_4_0]`), and all `m3_*` submodules (`[0_5_4_2]`).
- **Downstream Dependents:** Guarantees `100%` `V6`/`B3`/`E4b` prompt canon compliance across every neural Pyramid call.

## design

```yaml
inline:
  unified_up_instruction:
    designation: code (function)
    description: "Emits the verbatim canonical V6 upward abstraction prompt with E4b anti-overwrite clauses and zero summarize wording."
  unified_down_instruction:
    designation: code (function)
    description: "Emits the verbatim canonical B3 downward update prompt preserving verified local rules, marking Conflict:, and obeying E4b."
  format_templated_leaf_section:
    designation: code (function)
    description: "Formats a plain-English leaf section, prepends PRIOR NOTES & DEFINITIONS when present, and deduplicates via _merge_front_door_prior."
  LosslessMultiBasisPyramid:
    designation: code (class)
    description: "Executes 2d (Local/Global Up/Down) and block_3d/directed_3d KV transport with ResNet z=0 skip over 48-layer past_key_values."
```

Phase B target: `Research/pyramid_graph_model/module_arch/pyramid.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
