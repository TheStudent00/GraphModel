---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.unified_down_instruction
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: unified_down_instruction
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_3_unified_down_instruction/CORE_0_5_2_0_3_unified_down_instruction.md
super_node:
    name: pyramid
    path: ../CORE_0_5_2_0_pyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_3 — unified_down_instruction

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.unified_down_instruction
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

Emits the verbatim empirically-proven `B3` unified downward update prompt with explicit `Conflict:` marking, resolved module identity, optional focus prefix, and the `E4b` anti-overwrite policy.

## algorithm_and_behavior

1. **Ignore Internal Stage Tag:** Accept `stage_label` for call-site compatibility (`del stage_label`) and exclude it from output.
2. **Resolve Identity & Focus:** Build `id_prefix` via `resolve_module_identity(module_identity)` and optional `focus_prefix` from `focus_note.strip()`.
3. **Assemble Verbatim `B3` + `E4b` Body:**
   - Instruct the model to update the technical brief for `SECTION TO UPDATE` using `BROADER CONTEXT`.
   - Mandate preserving all verified rules, constants, operators, exceptions, signatures, and backward-compatibility constraints in `SECTION TO UPDATE` while pulling in details from `BROADER CONTEXT` that apply to, clarify, connect to, reprioritize, or conflict with `SECTION TO UPDATE` (omitting unrelated components).
   - Prioritize concrete technical requirements over narrative background when space is tight, explicitly mark `Conflict:` on any value discrepancy, avoid meta-openers, and emit no solution code.
   - Append the verbatim `E4b` `PRIOR NOTES & DEFINITIONS` anti-overwrite directive ending with `Relation to Prior Notes:` and `Needs Verification:`.
4. **Purity Gate:** Run `rcg_ee.assert_lexical_purity(instr, context_label="unified_down_instruction")` before returning.

## rcg_and_kv_invariants

- **Local-Fact Anchoring:** Prevents higher-level global context from overwriting verified local constraints during `Global Down`, `Local Down`, and `ResNet z=0` anchor skips.
- **Discrepancy Surfacing:** Enforces the exact `Conflict:` marker consumed by downstream `M3A`/`M3B`/`M4` diagnostic checks.

## edge_cases_and_failure_modes

- **Banned Vocabulary in `focus_note`:** Fails loudly via `assert_lexical_purity` prior to GPU dispatch.
- **Empty `focus_note` / `module_identity`:** Emits clean left-aligned `B3` prompt text with zero double spaces or stray newlines.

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
  description: Optional plain-English focus sentence prepended before the B3 body.
outputs:
  name: instruction
  type: str
  description: 'Lexically pure canonical B3 downward update instruction with Conflict: and E4b clauses.'
raises:
- type: ValueError
  description: Raised by assert_lexical_purity on banned vocabulary.
co_nodes:
- name: resolve_module_identity
  contract: Resolves module_identity to canonical persona sentence.
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::unified_down_instruction`.
