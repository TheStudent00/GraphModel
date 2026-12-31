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
    - name: slice_half_lapped_sections
      path: node_0_5_2_0_0_slice_half_lapped_sections/CORE_0_5_2_0_0_slice_half_lapped_sections.md
    - name: resolve_module_identity
      path: node_0_5_2_0_1_resolve_module_identity/CORE_0_5_2_0_1_resolve_module_identity.md
    - name: unified_up_instruction
      path: node_0_5_2_0_2_unified_up_instruction/CORE_0_5_2_0_2_unified_up_instruction.md
    - name: unified_down_instruction
      path: node_0_5_2_0_3_unified_down_instruction/CORE_0_5_2_0_3_unified_down_instruction.md
    - name: format_templated_leaf_section
      path: node_0_5_2_0_4_format_templated_leaf_section/CORE_0_5_2_0_4_format_templated_leaf_section.md
    - name: LosslessPyramidResult
      path: node_0_5_2_0_5_LosslessPyramidResult/CORE_0_5_2_0_5_LosslessPyramidResult.md
    - name: LosslessMultiBasisPyramid
      path: node_0_5_2_0_6_LosslessMultiBasisPyramid/CORE_0_5_2_0_6_LosslessMultiBasisPyramid.md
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

- [slice_half_lapped_sections](node_0_5_2_0_0_slice_half_lapped_sections/CORE_0_5_2_0_0_slice_half_lapped_sections.md) — Deterministically slices input specification text on line boundaries into overlapping windows (`section_size=480`, `overlap_ratio=0.5` default) without splitting identifiers mid-line unless a single line exceeds budget.
- [resolve_module_identity](node_0_5_2_0_1_resolve_module_identity/CORE_0_5_2_0_1_resolve_module_identity.md) — Maps a module key, dotted core tag, liaison alias, or pre-formatted plain-English persona sentence to its locked canonical identity in `CANONICAL_MODULE_IDENTITIES`.
- [unified_up_instruction](node_0_5_2_0_2_unified_up_instruction/CORE_0_5_2_0_2_unified_up_instruction.md) — Emits the verbatim empirically-proven `V6` upward abstraction prompt with resolved module identity, optional focus prefix, and the `E4b` `PRIOR NOTES & DEFINITIONS` anti-overwrite policy.
- [unified_down_instruction](node_0_5_2_0_3_unified_down_instruction/CORE_0_5_2_0_3_unified_down_instruction.md) — Emits the verbatim empirically-proven `B3` unified downward update prompt with explicit `Conflict:` marking, resolved module identity, optional focus prefix, and the `E4b` anti-overwrite policy.
- [format_templated_leaf_section](node_0_5_2_0_4_format_templated_leaf_section/CORE_0_5_2_0_4_format_templated_leaf_section.md) — Wraps a sliced section in plain-English framing (`Section i of N`, capture goal, canonical `--- PRIOR NOTES & DEFINITIONS ---` block with `E4b` caveat, and `--- Section Text ---`) alongside idempotent front-door prior deduplication.
- [LosslessPyramidResult](node_0_5_2_0_5_LosslessPyramidResult/CORE_0_5_2_0_5_LosslessPyramidResult.md) — Immutable-contract dataclass capturing all sliced sections, full 5-stage 48-layer KV handle lineage, `apex_handle`, anchored `leaf_handles`, `3D` pairwise grid handles, relevance gains, call counts, and elapsed latency.
- [LosslessMultiBasisPyramid](node_0_5_2_0_6_LosslessMultiBasisPyramid/CORE_0_5_2_0_6_LosslessMultiBasisPyramid.md) — Multi-basis (`2d`, `block_3d`, `directed_3d`, `anchor_3d`) 48-layer lossless KV Pyramid engine executing adaptive-chunked `encode_batch` / `mix_batch`, 4-phase 2D transport, and 3D pairwise grid collapse with ResNet `z=0` skip.

## definition

Core multi-basis 48-layer lossless KV Pyramid engine and canonical prompt-template source of truth (`Research/pyramid_graph_model/module_arch/pyramid.py`; compat `lossless_trinity_pyramid.py`). Executes `2d` (`Local Up`, `Global Up`, `Global Down`, `Local Down`) and `block_3d` / `directed_3d` / `anchor_3d` (`T[i <- j]` with ResNet `z=0` skip) over RoPE-aligned 48-layer `past_key_values` (`attention_gain_v1`), anchored to the verbatim `V6`, `B3`, and `E4b` plain-English prompt templates and `CANONICAL_MODULE_IDENTITIES`.

## canonical_prompt_templates_and_identities

1. **Single Source of Truth for `UP` (`V6`) and `DOWN` (`B3`):**
   - `unified_up_instruction` implements the locked `V6` upward abstraction template: decants provided sections into one dense higher-level technical brief preserving exact rules, cross-section couplings, constants, operators, and signatures with zero meta-openers and zero solution code.
   - `unified_down_instruction` implements the locked `B3` unified downward update template: preserves every verified local rule, constant, operator, exception, signature, and backward-compatibility constraint in `SECTION TO UPDATE` while infusing details from `BROADER CONTEXT` that apply to, clarify, connect to, reprioritize, or conflict with it (leaving out unrelated components), explicitly marking `Conflict:` on any value discrepancy.
   - Both templates carry the verbatim `E4b` `PRIOR NOTES & DEFINITIONS` anti-overwrite clause (`Relation to Prior Notes: agrees | conditional special case | contradiction` and `Needs Verification: none | <note_id> — <short reason>`).
2. **Templated Leaf Sections & Zero Jargon:**
   - `format_templated_leaf_section` frames each input leaf in clean plain English, prepending `--- PRIOR NOTES & DEFINITIONS ---` when prior notes exist and deduplicating already-prepended front-door blocks via idempotent prior merging.
   - Internal `PlanPlan` vocabulary and latent-transport jargon never leak into 14B prompts.
3. **Canonical Module & Liaison Identities:**
   - `resolve_module_identity` resolves `CANONICAL_MODULE_IDENTITIES` for all five modules (`input_analysis`, `operations_coordinating`, `code_implementation`, `laboratory`, `final_delivery`), three `local_depth=0` liaisons (`code_implementation_liaison`, `laboratory_liaison`, `final_delivery_liaison`), and sub-modules (`node_design`, `node_implementation`, `verification`).

## co_node_boundaries

- **Upstream Premises:** 48-layer KV vault handles and `4D` `attention_gain_v1` weights from `[0_5_0]` (`reflective_call_graph`).
- **Co-Nodes:** Imported by `core` (`[0_5_2_1]`), `trinity` (`[0_5_2_2]`), `m1_input_analysis` (`[0_5_4_0]`), and all `m3_*` submodules (`[0_5_4_2]`).
- **Downstream Dependents:** Guarantees `100%` `V6`/`B3`/`E4b` prompt canon compliance and lossless 48-layer KV lineage across every neural Pyramid call.

## design

```yaml
sub_nodes:
- slice_half_lapped_sections
- resolve_module_identity
- unified_up_instruction
- unified_down_instruction
- format_templated_leaf_section
- LosslessPyramidResult
- LosslessMultiBasisPyramid
co_nodes:
- id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node
  name: node
  contract: Provides TwoRCGBridge.attach_core_front_door_context and 48-layer RCG 2 KV handles.
- id: graph_model.pyramid_unified_five_module_mind.module_architecture.core
  name: core
  contract: Wraps LosslessMultiBasisPyramid inside LosslessCore with front-door certainty gains.
```

Phase B target: `Research/pyramid_graph_model/module_arch/pyramid.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
