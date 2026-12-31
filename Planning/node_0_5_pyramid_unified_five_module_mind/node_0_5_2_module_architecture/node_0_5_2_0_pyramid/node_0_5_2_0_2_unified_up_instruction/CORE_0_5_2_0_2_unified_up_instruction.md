---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.unified_up_instruction
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: unified_up_instruction
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_2_unified_up_instruction/CORE_0_5_2_0_2_unified_up_instruction.md
super_node:
    name: pyramid
    path: ../CORE_0_5_2_0_pyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_2 — unified_up_instruction

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.unified_up_instruction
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

Emits the verbatim empirically-proven `V6` upward abstraction prompt with resolved module identity, optional focus prefix, and the `E4b` `PRIOR NOTES & DEFINITIONS` anti-overwrite policy.

## algorithm_and_behavior

1. **Ignore Internal Stage Tag:** Accept `stage_label` for call-site compatibility (`del stage_label`) and never interpolate internal stage labels into the LLM prompt.
2. **Resolve Identity & Focus:**
   - Compute `resolved_id = resolve_module_identity(module_identity)`.
   - Build `id_prefix = f"Module Identity: {resolved_id}\n"` when non-empty, else `""`.
   - Build `focus_prefix = f"{focus_note.strip()} "` when `focus_note` has non-whitespace text, else `""`.
3. **Assemble Verbatim `V6` + `E4b` Body:**
   - Core directive: instruct the model to abstract the provided sections into one dense higher-level technical brief, stating exact rules, cross-section couplings, constants, operators, and signatures directly—never wasting characters on meta-openers or historical filler, and never writing solution code.
   - `E4b` prior-notes clause: instruct that if `PRIOR NOTES & DEFINITIONS` are provided, treat them as prior working knowledge rather than infallible truth, never silently overwrite explicit facts in the sections, and end with `Relation to Prior Notes: agrees | conditional special case | contradiction` and `Needs Verification: none | <note_id> — <short reason>` when prior notes are present.
4. **Purity Gate:** Invoke `rcg_ee.assert_lexical_purity(instr, context_label="unified_up_instruction")` before returning `instr`.

## rcg_and_kv_invariants

- **Zero Compression-Drift Wording:** Prompt body strictly avoids lossy compression verbs that cause small models to drop exact constants, edge cases, or operator tables.
- **Single Source of Truth:** All upward Pyramid mixing across `M1`, `M2`, `M3A`, `M3B`, and `M3C` calls this function directly rather than duplicating ad-hoc upward prompt strings.

## edge_cases_and_failure_modes

- **Forbidden Lexical Term in `focus_note` or `module_identity`:** `assert_lexical_purity` raises immediately before any GPU `mix_batch` call is dispatched.
- **Empty `module_identity`:** Cleanly omits the `Module Identity:` line without leaving leading blank lines.

## design

```yaml
inputs:
- name: module_identity
  type: str
  default: ''
  description: Module/liaison key or plain-English persona sentence.
- name: stage_label
  type: str
  default: ''
  description: Ignored compatibility label; never leaked into prompt text.
- name: focus_note
  type: str
  default: ''
  kw_only: true
  description: Optional plain-English focus sentence prepended before the V6 body.
outputs:
  name: instruction
  type: str
  description: Lexically pure canonical V6 upward abstraction instruction with E4b prior-notes clause.
raises:
- type: ValueError
  description: Raised by assert_lexical_purity if caller injects banned socio-familial or internal jargon
    terms.
co_nodes:
- name: resolve_module_identity
  contract: Resolves module_identity to a canonical plain-English persona sentence.
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::unified_up_instruction`.
