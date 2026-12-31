---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.scan_input_glossary_and_rcg_matches
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: scan_input_glossary_and_rcg_matches
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/node_0_5_0_0_1_6_scan_input_glossary_and_rcg_matches/CORE_0_5_0_0_1_6_scan_input_glossary_and_rcg_matches.md
super_node:
    name: TwoRCGBridge
    path: ../CORE_0_5_0_0_1_TwoRCGBridge.md
sub_nodes: []
---

# CORE 0_5_0_0_1_6 — scan_input_glossary_and_rcg_matches

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.scan_input_glossary_and_rcg_matches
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

Read-only `<1 ms` scope-aware scanner that extracts explicit `@rcg/...` references via `_RCG_REF_RE`, resolves `G3`-isolated glossary definitions (overlaying matching narrower scopes over `@rcg/global` without cross-scope leaks), scores non-falsified `vault.headers` by `key_sig64` cosine similarity + identifier overlap + ref/symbol bonuses up to `top_k`, and collects live `RCG 2` latent handles and gains.

## rcg_reads_and_writes

- **Reads:** `self.epistemic.glossary_terms`, `self._scoped_glossary`, `self._glossary_latents`, `self.vault.headers`, `self._data_artifact_symbols`, `self._is_handle_live(...)`, and `self.build_active_rcg2_context(matched_node_ids, backend, query_sig64=q_sig64)`.
- **Writes:** None directly to persistent glossary or `RCG 1` (pure read-only lookup; note `build_active_rcg2_context` may propagate `self.circuit` messages when `matched_node_ids` are in `self.circuit.headers`).

## algorithm_and_branching

1. **Extract Explicit Refs & Cap:** `text = raw_text or ''`, `eff_scope = (scope_node_id or '@rcg/global').strip() or '@rcg/global'`, `rcg_refs = sorted(set(_RCG_REF_RE.findall(text)))`, `cap = max(1, int(top_k))`.
2. **Assemble `G3`-Isolated Eligible Glossary Map:** Seed `eligible` from `self.epistemic.glossary_terms` and `self._scoped_glossary.get('@rcg/global', {})` with `is_scoped_override=False`. If `eff_scope != '@rcg/global'`, select `matching_scopes = [sc for sc in self._scoped_glossary if sc != '@rcg/global' and (sc == eff_scope or eff_scope.startswith(sc.rstrip('/') + '/'))]`, sort by `len(sc)` ascending, and overlay each matching scope onto `eligible` with `is_scoped_override=True`.
3. **Word-Boundary Glossary Matching:** For each entry in `eligible.values()`, test `re.search(rf'(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])', text, re.IGNORECASE)` and append up to `cap` matches.
4. **Non-Falsified Vault Header Scoring:** Compute `q_sig64 = compute_key_sig64(text or 'empty')` and `q_tokens = set(_ID_TOKEN_RE.findall(text))`. For each `(nid, hdr)` in `self.vault.headers.items()` with `not hdr.falsified`: compute `sim = cosine_sim(q_sig64, hdr.key_sig64)`, `overlap = len(q_tokens & n_tokens) / max(1, len(n_tokens))`, `ref_bonus = 0.5` if any `ref` matches `nid`, `sym_bonus = 0.35` if `q_tokens & self._data_artifact_symbols.get(nid, set())`, and `score = 0.55 * sim + 0.45 * overlap + ref_bonus + sym_bonus`. Keep entries with `score > 0.12 or ref_bonus > 0.0 or sym_bonus > 0.0`, sort by `(-score, nid)`, slice `[:cap]`.
5. **Assemble Live `RCG 2` Handles & Gains:** When `backend is not None`, emit live glossary latent handles at `gain = 1.25`, then merge `build_active_rcg2_context(matched_node_ids, backend, query_sig64=q_sig64)['latent_gains']`. Return `{'rcg_refs', 'glossary_matches', 'matched_node_ids', 'latent_ids', 'latent_gains'}`.

## edge_cases_and_invariants

- **Zero Cross-Scope Leaks:** An override under `@rcg/scope_a` matches inside `@rcg/scope_a` and `@rcg/scope_a/sub` ONLY; querying `@rcg/scope_b` or `@rcg/global` sees only `@rcg/global`.
- **Falsified Node Exclusion:** Nodes with `hdr.falsified == True` are strictly skipped during vault matching.
- **Top-`k` Guard:** `cap = max(1, int(top_k))` enforces at least 1 slot even if a caller passes `top_k <= 0`.

## design

```yaml
inputs:
  - name: raw_text
    type: str
    kind: positional_or_keyword
    description: "Prompt or query text to scan for @rcg/* refs, glossary terms, and prior nodes."
  - name: backend
    type: Any
    default: null
    kind: positional_or_keyword
    description: "Optional latent backend used to verify live handles and collect RCG 2 gains."
  - name: top_k
    type: int
    default: 6
    kind: positional_or_keyword
    description: "Maximum number of glossary matches and matched_node_ids to return."
  - name: scope_node_id
    type: str
    default: "@rcg/global"
    kind: positional_or_keyword
    description: "Focal @rcg/... scope governing G3 scoped glossary overlay."
outputs:
  name: scan_result
  type: Dict[str, Any]
  description: "Dict {rcg_refs, glossary_matches, matched_node_ids, latent_ids, latent_gains}."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.register_glossary_term
    name: register_glossary_term
    contract: "Populates _scoped_glossary and _glossary_latents read during scan."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Supplies WarmHeader gains and multi-hop context via build_active_rcg2_context."
```

```python
def scan_input_glossary_and_rcg_matches(
    self,
    raw_text: str,
    backend: Any = None,
    top_k: int = 6,
    scope_node_id: str = "@rcg/global",
) -> Dict[str, Any]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
