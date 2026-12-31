---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.register_glossary_term
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: register_glossary_term
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/node_0_5_0_0_1_3_register_glossary_term/CORE_0_5_0_0_1_3_register_glossary_term.md
super_node:
    name: TwoRCGBridge
    path: ../CORE_0_5_0_0_1_TwoRCGBridge.md
sub_nodes: []
---

# CORE 0_5_0_0_1_3 — register_glossary_term

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.register_glossary_term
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

Registers a glossary term and definition under `@rcg/global` or a `G3`-isolated `scope_node_id` inside `self._scoped_glossary`, upserts global entries into `self.epistemic.glossary_terms` without allowing narrower scoped overrides to overwrite global truth, and encodes/caches deduplicated live `RCG 2` latent handles in `self._glossary_latent_cache` keyed by `(term_lower, scope_node_id, definition)`.

## rcg_reads_and_writes

- **Reads:** `self._glossary_latent_cache.get((term_key, scope_clean, defn_clean))` and `self._is_handle_live(latent_id, backend)`.
- **Writes (Global Epistemic Store):** Calls `self.epistemic.upsert_glossary_term(...)` ONLY when `scope_clean == '@rcg/global'`, and writes `self._glossary_latents[term_key] = rec`.
- **Writes (Scoped Glossary & Latent Cache):** Updates `self._scoped_glossary.setdefault(scope_clean, {})[term_key] = rec` and `self._glossary_latent_cache[(term_key, scope_clean, defn_clean)] = rec`.

## algorithm_and_branching

1. **Normalize & Validate:** Strip `term` and `definition`; if either is empty, raise `ValueError('Glossary term and definition must be non-empty.')`. Normalize `scope_clean = (scope_node_id or '@rcg/global').strip() or '@rcg/global'` and `src_clean = (source_node_id or '@rcg/input_analysis').strip() or '@rcg/input_analysis'`. Run `rcg_ee.assert_lexical_purity(f'{term_clean} {defn_clean}', context_label='register_glossary_term')`.
2. **G3 Global Isolation Gate:** Compute `term_key = term_clean.lower()`. If `scope_clean == '@rcg/global'`, call `self.epistemic.upsert_glossary_term(term_clean, defn_clean, scope_node_id='@rcg/global', source_node_id=src_clean)`; otherwise leave `self.epistemic.glossary_terms` untouched.
3. **Deduplicated Latent Handle Resolution:** Look up `ckey = (term_key, scope_clean, defn_clean)` in `self._glossary_latent_cache`. If `cached` exists AND (`backend is None` OR (`cached.get('latent_id')` and `self._is_handle_live(str(cached['latent_id']), backend)`)), reuse `latent_id` and `sig64` with `0` GPU encodes.
4. **Fresh Backend Encoding:** Otherwise if `backend is not None`, set `scope_suffix = f' (scope: {scope_clean})' if scope_clean != '@rcg/global' else ''` and call `backend.encode_batch([{'text': f'Definition of {term_clean}{scope_suffix}: {defn_clean}', 'tag': f'glossary.{term_clean}'}], max_vecs=0)[0]` extracting `latent_id` and `sig64`.
5. **Record & Return:** Build `rec = {'term': term_clean, 'definition': defn_clean, 'scope': scope_clean, 'source': src_clean, 'latent_id': latent_id, 'sig64': sig64}`, store in `_scoped_glossary`, `_glossary_latent_cache`, and (when global) `_glossary_latents`, then return `rec`.

## edge_cases_and_invariants

- **`G3` Scoped Isolation:** Registering under `@rcg/mod_a` never overwrites `@rcg/global` inside `self.epistemic.glossary_terms` or `self._scoped_glossary['@rcg/global']`.
- **Zero Redundant GPU Encodes:** Identical `(term_lower, scope_node_id, definition)` tuples with a live handle hit `_glossary_latent_cache` with zero `encode_batch` calls.
- **Backend-Optional Mode:** Works cleanly when `backend=None` (storing `latent_id=None`, `sig64=[]`) and later encodes on demand once a live `backend` is passed.

## design

```yaml
inputs:
  - name: term
    type: str
    kind: positional_or_keyword
    description: "Glossary symbol or term name (non-empty after strip)."
  - name: definition
    type: str
    kind: positional_or_keyword
    description: "Canonical plain-English definition for the term."
  - name: backend
    type: Any
    default: null
    kind: positional_or_keyword
    description: "Optional latent backend for encoding deduplicated RCG 2 glossary handles."
  - name: scope_node_id
    type: str
    default: "@rcg/global"
    kind: positional_or_keyword
    description: "Owning @rcg/... scope isolating scoped overrides from global definitions."
  - name: source_node_id
    type: str
    default: "@rcg/input_analysis"
    kind: positional_or_keyword
    description: "Provenance @rcg/... node identifier that supplied the definition."
outputs:
  name: rec
  type: Dict[str, Any]
  description: "Glossary record {term, definition, scope, source, latent_id, sig64}."
raises:
  - type: ValueError
    description: "Raised if term or definition is empty, or if lexical purity fails."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.scan_input_glossary_and_rcg_matches
    name: scan_input_glossary_and_rcg_matches
    contract: "Reads _scoped_glossary and _glossary_latents without cross-scope leaks."
```

```python
def register_glossary_term(
    self,
    term: str,
    definition: str,
    backend: Any = None,
    scope_node_id: str = "@rcg/global",
    source_node_id: str = "@rcg/input_analysis",
) -> Dict[str, Any]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
