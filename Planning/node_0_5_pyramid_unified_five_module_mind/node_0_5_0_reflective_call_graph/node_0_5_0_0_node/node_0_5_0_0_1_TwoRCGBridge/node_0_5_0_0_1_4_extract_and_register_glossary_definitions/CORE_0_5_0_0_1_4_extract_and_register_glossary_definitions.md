---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.extract_and_register_glossary_definitions
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: extract_and_register_glossary_definitions
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/node_0_5_0_0_1_4_extract_and_register_glossary_definitions/CORE_0_5_0_0_1_4_extract_and_register_glossary_definitions.md
super_node:
    name: TwoRCGBridge
    path: ../CORE_0_5_0_0_1_TwoRCGBridge.md
sub_nodes: []
---

# CORE 0_5_0_0_1_4 — extract_and_register_glossary_definitions

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.extract_and_register_glossary_definitions
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [TwoRCGBridge](../CORE_0_5_0_0_1_TwoRCGBridge.md)

## sub_nodes

*(none — leaf node)*

## definition

Zero-LLM `<1 ms` deterministic glossary extractor that invokes `_strip_prior_notes_header(raw_text)` first to prevent self-ingestion, matches 8 prioritized regex definition patterns (`_PAT_SCOPED_OVERRIDE`, `_PAT_DEFINE_EXPLICIT`, `_PAT_WALRUS_DEF`, `_PAT_BOLD_COLON`, `_PAT_BACKTICK_DEF`, `_PAT_NL_DEF`, `_PAT_IDENT_COLON`, `_PAT_PY_SIG`), filters structural headings/harness metadata/truncated trailing colons via `_SCANNER_STOP_LABELS`, preserves richer existing definitions over shorter signatures, and delegates new entries to `register_glossary_term`.

## rcg_reads_and_writes

- **Reads:** `raw_text`, `self._scoped_glossary`, `self.epistemic.glossary_terms`, `self._is_handle_live(...)`, and module-level `_SCANNER_STOP_LABELS` + 8 compiled regexes.
- **Writes:** Calls `self.register_glossary_term(term_clean, defn_clean, backend=backend, scope_node_id=eff_scope, source_node_id=src_clean)` for every newly discovered or upgraded definition.

## algorithm_and_branching

1. **Self-Ingestion Guard:** Normalize `default_scope` and `src_clean`. Call `stripped_text = _strip_prior_notes_header(raw_text)`; if blank, return `[]`.
2. **Prioritized Line-by-Line Regex Cascade:** For each non-empty line:
   - First match `_PAT_SCOPED_OVERRIDE` (`^(?:[-*]\s*)?(?:For|In|Under)\s+(scope)\s*,\s*term\s*(?:means|is defined as|:)\s*defn`): if `raw_scope` starts with `@rcg/`, use it verbatim; else slugify `re.sub(r'[^A-Za-z0-9_.-]+', '_', raw_scope).strip('_').lower()` into `f'@rcg/scope/{slug}'`.
   - Next match `_PAT_DEFINE_EXPLICIT`, `_PAT_WALRUS_DEF`, `_PAT_BOLD_COLON`, `_PAT_BACKTICK_DEF` in order.
   - Next match `_PAT_NL_DEF` (`means` / `is defined as`), then `_PAT_IDENT_COLON` (PascalCase/snake_case identifier followed by `:`), then `_PAT_PY_SIG` (`def`/`class name(sig): # comment` -> `f'{sym}{sig}' + (f' — {cmt}' if cmt else '')`, marked `is_sig=True`).
3. **Anti-Pollution & Truncated-Colon Filtering:** Strip backticks/asterisks from `term_clean`. Reject if `not term_clean`, `not defn_clean`, `tkey in _SCANNER_STOP_LABELS` (structural labels like `goal`, `section`, `example`, `url`, `defined terms`, `prior notes`, `inputs`, `outputs`, `status`, etc.), `len(term_clean) < 2`, `len(defn_clean) < 3` (filters truncated trailing-colon headings), `term_clean.startswith('@rcg')`, `tkey.startswith('http')`, or `defn_clean.startswith('//')`.
4. **Multi-Line / Richness Preservation & Idempotency:** Look up `existing` in `self._scoped_glossary.get(eff_scope, {}).get(tkey)` (fallback `self.epistemic.glossary_terms` when `@rcg/global`). If `is_sig` and `existing` already has `len(existing['definition']) >= len(defn_clean)`, skip so a bare signature never overwrites a richer prose definition. If `existing['definition'] == defn_clean` and handle is live (or `backend is None`), skip without re-encoding. Otherwise call `register_glossary_term` (catching `ValueError` safely) and append to `ingested`.

## edge_cases_and_invariants

- **Zero Re-Ingestion:** Stripping prior notes headers before scanning guarantees `attach_core_front_door_context` never turns its own `Defined Terms:` / `Prior Notes:` lines into new glossary entries.
- **Truncated Trailing Colons:** Lines ending in `:` with no body or `<3` chars fail regex `+` or `len(defn_clean) < 3` and are dropped cleanly.
- **Multi-Line Colon Preservation:** When definitions span lines or carry embedded colons inside the RHS (`(.+?)`), the RHS is preserved intact without splitting on internal colons.
- **Deterministic Sub-Millisecond Latency:** Pure compiled Python regexes; `0` LLM calls.

## design

```yaml
inputs:
  - name: raw_text
    type: str
    kind: positional_or_keyword
    description: "Raw module input text to scan for explicit, NL, scoped, and signature definitions."
  - name: scope_node_id
    type: str
    default: "@rcg/global"
    kw_only: true
    kind: kw_only
    description: "Default @rcg/... scope for non-scoped-override definitions."
  - name: source_node_id
    type: str
    default: "@rcg/scanner"
    kw_only: true
    kind: kw_only
    description: "Provenance @rcg/... node ID attached to ingested records."
  - name: backend
    type: Any
    default: null
    kw_only: true
    kind: kw_only
    description: "Optional latent backend passed through to register_glossary_term."
outputs:
  name: ingested
  type: List[Dict[str, Any]]
  description: "List of newly registered or upgraded glossary records."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node._strip_prior_notes_header
    name: _strip_prior_notes_header
    contract: "Strips any prior-notes block before regex matching."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.register_glossary_term
    name: register_glossary_term
    contract: "Stores each accepted term with G3 scope isolation and latent handle deduplication."
```

```python
def extract_and_register_glossary_definitions(
    self,
    raw_text: str,
    *,
    scope_node_id: str = "@rcg/global",
    source_node_id: str = "@rcg/scanner",
    backend: Any = None,
) -> List[Dict[str, Any]]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
