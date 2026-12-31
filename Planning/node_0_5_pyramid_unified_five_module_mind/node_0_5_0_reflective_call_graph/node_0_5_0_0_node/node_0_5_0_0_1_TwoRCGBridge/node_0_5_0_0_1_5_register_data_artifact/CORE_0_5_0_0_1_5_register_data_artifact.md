---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.register_data_artifact
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: register_data_artifact
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/node_0_5_0_0_1_5_register_data_artifact/CORE_0_5_0_0_1_5_register_data_artifact.md
super_node:
    name: TwoRCGBridge
    path: ../CORE_0_5_0_0_1_TwoRCGBridge.md
sub_nodes: []
---

# CORE 0_5_0_0_1_5 — register_data_artifact

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.register_data_artifact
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

Registers an isolated `M1` verbatim data/example/table/file-pointer artifact into the `Reflective Call Graph`: creates a `co_node` `WarmHeader` under `@rcg/input_analysis/overview` with `certainty_u=0.95`, computes `key_sig64`, encodes a canonical `'rcg2_data_artifact'` handle in `RCG 2` when `backend` is present, registers a companion glossary term, indexes `_data_artifact_symbols` for scanner retrieval bonuses, binds `data_for` connectors in `ActiveRCGCircuit` / `RCGConnectorRegistry`, and persists full verbatim JSON under `archive_root / 'data_artifacts' / '<slug>.json'`.

## rcg_reads_and_writes

- **Reads:** `artifact: Dict[str, Any]` keys (`name`, `node_id`, `format`, `kind`, `row_count`, `file_path`, `description`, `raw_text`, `worked_examples_by_symbol`) and `self.archive_root`.
- **Writes (RCG 1 Disk):** Writes JSON payload to `self.archive_root / 'data_artifacts' / f'{safe_slug}.json'`.
- **Writes (RCG 2 Vault, Symbols & Connectors):** Registers `WarmHeader` in `self.vault` (`designation='co_node'`, `super_node_id='@rcg/input_analysis/overview'`, `certainty_u=0.95`), encodes `'rcg2_data_artifact'` in `self.vault`, updates `self._node_latent_ids[node_id]` and `self._data_artifact_symbols[node_id]`, registers a glossary entry via `self.register_glossary_term`, and binds `data_for` connectors via `self.connector_registry.bind('data_for', node_id, ...)` and `self.circuit.add_edge`.

## algorithm_and_branching

1. **Normalize Metadata & Purity:** Extract `slug`, `node_id = artifact.get('node_id') or f'@rcg/input_analysis/data/{slug}'`, `fmt`, `kind`, `row_count`, `file_path`, `desc`, and `sym_map = dict(artifact.get('worked_examples_by_symbol') or {})`. Sort `syms = sorted(sym_map.keys())`. Build `anchor_text` appending `symbols=...` if `syms` is non-empty; run `rcg_ee.assert_lexical_purity` (falling back to `rcg_ee._sanitize_for_rcg` on `ValueError` so raw task tables never crash registration).
2. **Vault WarmHeader & Sig64:** Compute `tri = tri_coupled_certainty(0.95, alpha=self.alpha, num_rungs=self.num_rungs)` and register `hdr` in `self.vault` as `designation='co_node'`, `super_node_id='@rcg/input_analysis/overview'`. If `not hdr.key_sig64`, set `compute_key_sig64(f'{node_id} {anchor_text}')` and `self.vault.persist()`.
3. **RCG 2 Latent Handle & Connector Binding:** If `backend is not None`, encode sorted JSON metadata `{node_id, kind, format, description, file_path, row_count, symbols}` via `self.vault.encode_and_append(node_id, 'rcg2_data_artifact', ..., verified_rung0=True, export_snapshot=False, rollup_super_node=False)` and store `self._node_latent_ids[node_id]`. Bind `data_for` edge from `node_id` to `@rcg/input_analysis/overview` (and target symbol nodes present in `self.circuit.headers`) in `self.connector_registry` / `self.circuit`.
4. **Glossary & Symbol Index:** Register glossary term `g_term` (valid identifier or `f'data_{abs(hash(node_id)) % 100000}'`) with `anchor_text[:200]`. If `syms` is non-empty, set `self._data_artifact_symbols[node_id] = set(syms)`.
5. **Persist Verbatim RCG 1 JSON & Return:** If `self.archive_root.is_dir()`, write `data_artifacts/{safe_slug}.json` containing `raw_text` and `worked_examples_by_symbol`, then return `{'node_id', 'name', 'latent_id', 'glossary_term', 'artifact_path'}`.

## edge_cases_and_invariants

- **Rules-vs-Verbatim-Data Isolation:** Raw table rows and `worked_examples_by_symbol` live in `data_artifacts/<slug>.json` and `RCG 2` metadata handles—never injected inline into system/contract rules.
- **Sanitization Fallback:** If verbatim user data contains a forbidden lexical token, `_sanitize_for_rcg` sanitizes the RCG anchor summary while preserving the raw JSON file intact.
- **Retrieval Boost Coupling:** `self._data_artifact_symbols[node_id]` grants a `+0.35` retrieval bonus in `scan_input_glossary_and_rcg_matches` whenever a prompt mentions a symbol covered by the artifact.

## design

```yaml
inputs:
  - name: artifact
    type: Dict[str, Any]
    kind: positional_or_keyword
    description: "Isolated M1 artifact dict (name, node_id, kind, format, row_count, file_path, description, raw_text, worked_examples_by_symbol)."
  - name: backend
    type: Any
    default: null
    kind: positional_or_keyword
    description: "Optional latent backend for encoding the RCG 2 metadata handle."
outputs:
  name: registration
  type: Dict[str, Any]
  description: "Dict {node_id, name, latent_id, glossary_term, artifact_path}."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
    name: connector
    contract: "Binds typed data_for connectors linking verbatim data nodes to specification/symbol nodes."
  - id: graph_model.pyramid_unified_five_module_mind.five_module_mind.m1_input_analysis
    name: m1_input_analysis
    contract: "Produces isolated verbatim data/example artifacts during M1 Rules-vs-Data split."
```

```python
def register_data_artifact(
    self,
    artifact: Dict[str, Any],
    backend: Any = None,
) -> Dict[str, Any]: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
