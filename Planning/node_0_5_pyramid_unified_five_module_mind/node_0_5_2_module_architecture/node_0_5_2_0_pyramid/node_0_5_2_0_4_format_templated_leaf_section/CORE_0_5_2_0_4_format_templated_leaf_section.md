---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.format_templated_leaf_section
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: format_templated_leaf_section
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_4_format_templated_leaf_section/CORE_0_5_2_0_4_format_templated_leaf_section.md
super_node:
    name: pyramid
    path: ../CORE_0_5_2_0_pyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_4 — format_templated_leaf_section

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.format_templated_leaf_section
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid](../CORE_0_5_2_0_pyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Wraps a sliced section in plain-English framing (`Section i of N`, capture goal, canonical `--- PRIOR NOTES & DEFINITIONS ---` block with `E4b` caveat, and `--- Section Text ---`) alongside idempotent front-door prior deduplication.

## algorithm_and_behavior

1. **Lexical Purity Validation:** Run `rcg_ee.assert_lexical_purity` on both `section_text` (`leaf_section[section_idx]`) and `module_identity`.
2. **Idempotent `PRIOR NOTES & DEFINITIONS` Block Assembly:**
   - Trim `prior_s = prior_rcg_notes.strip()`.
   - When `prior_s` is non-empty:
     - If `prior_s` already starts with `--- PRIOR NOTES & DEFINITIONS ---`: check whether `"never silently overwrite"` is already present; if absent, inject the canonical `E4b` caveat line immediately after the header; if present, keep `prior_s` untouched (zero duplicated headers or caveats).
     - Otherwise prepend both `--- PRIOR NOTES & DEFINITIONS ---` and the canonical `E4b` caveat line above `prior_s`.
   - When empty, set `prior_blk = ""`.
3. **Co-Helper `_merge_front_door_prior(prior_rcg_notes, prior_latent_ids, front_door_scan)`:**
   - Merges `front_door_scan["prior_notes_block"]` into existing prior notes line-by-line while stripping duplicate header/caveat lines (`--- PRIOR NOTES & DEFINITIONS ---`, `Prior Notes & Definitions:`, `Defined Terms:`, `Prior Notes:`).
   - Deduplicates `latent_ids` in stable insertion order across `prior_latent_ids` and `front_door_scan["latent_ids"]`.
4. **Emit Framed Leaf:** Return `Section {section_idx + 1} of {total_sections}\nGoal: Capture every exact rule, constant, operator, error condition, and function signature in this section.\n{prior_blk}--- Section Text ---\n{section_text}`.

## rcg_and_kv_invariants

- **Idempotent Multi-Pass Framing:** Calling `_merge_front_door_prior` followed by `format_templated_leaf_section` never duplicates the `--- PRIOR NOTES & DEFINITIONS ---` header or `E4b` caveat line even when prior notes already come pre-formatted from `[0_5_0_0]` `attach_core_front_door_context`.
- **1-Indexed Human Framing:** Converts 0-based `section_idx` into 1-based `Section {idx + 1} of {total}` for clean LLM positional grounding.

## edge_cases_and_failure_modes

- **Empty `prior_rcg_notes`:** Emits zero blank prior block or dangling separator lines.
- **Duplicate Latent IDs Across Scanner & Caller:** Preserves exact first-seen order without duplicate KV handle attachments in `forward`.

## design

```yaml
inputs:
- name: section_text
  type: str
  description: Raw sliced text of one leaf section.
- name: section_idx
  type: int
  description: Zero-based index of this section.
- name: total_sections
  type: int
  description: Total number of sliced sections in the pass.
- name: module_identity
  type: str
  description: Module identity string validated for lexical purity.
- name: prior_rcg_summary
  type: str
  default: ''
  description: Optional pre-formatted or plain prior RCG notes and glossary definitions.
outputs:
  name: templated_section
  type: str
  description: Plain-English framed section ready for 48-layer KV encoding.
raises:
- type: ValueError
  description: Raised if section_text or module_identity fails assert_lexical_purity.
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::format_templated_leaf_section` & `_merge_front_door_prior`.
