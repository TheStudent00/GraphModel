---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.resolve_module_identity
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: resolve_module_identity
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_1_resolve_module_identity/CORE_0_5_2_0_1_resolve_module_identity.md
super_node:
    name: pyramid
    path: ../CORE_0_5_2_0_pyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_1 — resolve_module_identity

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.resolve_module_identity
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

Maps a module key, dotted core tag, liaison alias, or pre-formatted plain-English persona sentence to its locked canonical identity in `CANONICAL_MODULE_IDENTITIES`.

## algorithm_and_behavior

1. **Normalize Input:** Coerce `raw = str(module_identity or "").strip()`. Return `""` if empty.
2. **Exact Registry Lookup:** Check `CANONICAL_MODULE_IDENTITIES` covering:
   - Five main modules: `input_analysis`, `operations_coordinating`, `code_implementation`, `laboratory`, `final_delivery`.
   - Three liaisons plus compatibility aliases: `code_implementation_liaison` / `coder_liaison`, `laboratory_liaison` / `lab_liaison`, `final_delivery_liaison` / `output_liaison`.
   - Sub-modules: `node_design`, `node_implementation`, `verification`.
3. **Plain-English Passthrough:** If `raw.startswith("You are ")`, return `raw` verbatim (supports custom caller-validated plain-English personas).
4. **Dotted Tag Fallback (`"." in raw`):**
   - Split rightmost segment `tail = raw.rsplit(".", 1)[-1]`; if found in `CANONICAL_MODULE_IDENTITIES`, return it.
   - Otherwise split leftmost segment `head = raw.split(".", 1)[0]`; if found in `CANONICAL_MODULE_IDENTITIES`, return it.
5. **Unknown Key:** Return `""` so callers omit the `Module Identity:` prefix rather than emitting raw internal tag strings into 14B prompts.

## rcg_and_kv_invariants

- **Zero Internal Jargon Leakage:** Every value in `CANONICAL_MODULE_IDENTITIES` is a single plain-English sentence starting with `"You are "` and passes `rcg_ee.assert_lexical_purity`.
- **Canonical + Alias Parity:** Legacy aliases (`coder_liaison`, `lab_liaison`, `output_liaison`) resolve to the exact same persona strings as canonical names (`code_implementation_liaison`, `laboratory_liaison`, `final_delivery_liaison`).

## edge_cases_and_failure_modes

- **None or Whitespace Input:** Safely returns `""` without raising `AttributeError`.
- **Dotted Core Tag (`"input_analysis.service"` or `"m3.node_design"`):** Resolves cleanly via `head` or `tail` fallback without leaking `.service` or `.state` suffixes into the prompt.

## design

```yaml
inputs:
- name: module_identity
  type: str
  default: ''
  description: Module key, liaison key, dotted core tag, or pre-resolved 'You are ...' persona sentence.
outputs:
  name: identity_sentence
  type: str
  description: Canonical plain-English module identity sentence, or empty string when unrecognized.
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::resolve_module_identity` & `CANONICAL_MODULE_IDENTITIES`.
