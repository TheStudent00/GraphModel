---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node._strip_prior_notes_header
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: _strip_prior_notes_header
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_2__strip_prior_notes_header/CORE_0_5_0_0_2__strip_prior_notes_header.md
super_node:
    name: node
    path: ../CORE_0_5_0_0_node.md
sub_nodes: []
---

# CORE 0_5_0_0_2 — _strip_prior_notes_header

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node._strip_prior_notes_header
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [node](../CORE_0_5_0_0_node.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministic idempotency helper that strips any leading or embedded `--- PRIOR NOTES & DEFINITIONS ---` or `Prior Notes & Definitions:` block from prompt text before regex glossary extraction so the front-door scanner never re-ingests its own previously prepended output.

## rcg_reads_and_writes

- **Reads:** Pure string input `raw_text: str` (handles `None` gracefully via `str(raw_text or '')`).
- **Writes:** None (pure deterministic string transformation).

## algorithm_and_branching

1. **Fast-Path Check:** Convert `text = str(raw_text or '')`. If neither `'--- PRIOR NOTES & DEFINITIONS ---'` nor `'Prior Notes & Definitions:'` appears in `text`, return `text` immediately in `O(n)`.
2. **Line State Machine (`in_prior_block = False`):** Iterate over `text.splitlines()`:
   - When `not in_prior_block`: if `stripped == '--- PRIOR NOTES & DEFINITIONS ---'` or `stripped.startswith('Prior Notes & Definitions:')`, set `in_prior_block = True` and skip the line; otherwise append `line` to `out_lines`.
   - When `in_prior_block`: if `stripped == '--- Section Text ---'`, exit block (`in_prior_block = False`) and keep `'--- Section Text ---'`; if `not stripped` (blank separator line), exit block (`in_prior_block = False`) and drop the blank line; if `stripped` starts with `'Treat the notes below'` or `'(Prior working knowledge'` or equals `'Defined Terms:'`, `'Prior Notes:'`, `'Prior Notes'`, or starts with `'- '` or `'* '`, stay inside the block and drop the line; otherwise exit block (`in_prior_block = False`) and keep `line`.
3. **Return:** Return `'\n'.join(out_lines).strip()`.

## edge_cases_and_invariants

- **Multi-Pass Idempotency:** Applying `_strip_prior_notes_header` once or multiple times on already-enriched prompts yields the exact clean underlying prompt body.
- **Embedded Section Preservation:** Preserves `'--- Section Text ---'` markers and all body lines following the blank separator after a prior-notes block.
- **Null/Empty Safety:** `None` or `''` returns `''` without raising `AttributeError`.

## design

```yaml
inputs:
  - name: raw_text
    type: str
    kind: positional_or_keyword
    description: "Raw prompt or section text that may contain a prepended or embedded Prior Notes & Definitions block."
outputs:
  name: cleaned_text
  type: str
  description: "Prompt text with any prior-notes block removed and surrounding whitespace stripped."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.extract_and_register_glossary_definitions
    name: extract_and_register_glossary_definitions
    contract: "Calls _strip_prior_notes_header before running glossary regex extraction."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.attach_core_front_door_context
    name: attach_core_front_door_context
    contract: "Calls _strip_prior_notes_header to guarantee front-door enrichment idempotency."
```

```python
def _strip_prior_notes_header(raw_text: str) -> str: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
