---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.archive_falsified_node
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: archive_falsified_node
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_4_belief_revision/node_0_5_0_4_4_archive_falsified_node/CORE_0_5_0_4_4_archive_falsified_node.md
super_node:
    name: belief_revision
    path: ../CORE_0_5_0_4_belief_revision.md
sub_nodes: []
---

# CORE 0_5_0_4_4 — archive_falsified_node

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.belief_revision.archive_falsified_node
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [belief_revision](../CORE_0_5_0_4_belief_revision.md)

## sub_nodes

*(none — leaf node)*

## definition

Persists contradicted draft candidates and retracted nodes into `RCG 1`'s compressed gzipped JSONL archive (`falsified_rcg_nodes.jsonl.gz`), binds a `falsified_by` `RCGConnector` edge in `ActiveRCGCircuit`, sets `WarmHeader.falsified = True` (and `DeepStackEntry.falsified = True` for non-`Rung 0` entries) in `TwoTierLatentVault`, and zeroes/clamps positive `attention_gain_v1` weights so falsified priors can never contaminate subsequent synthesis.

## rcg_reads_and_writes

- **Reads:** Falsified node metadata (`node_id`, `code_sha`, `wrong_code_or_hypothesis`, `falsifying_witness`, `knowably_isnt_violated`, `diff_vs_verified_winner`), `ActiveRCGCircuit`, `RCGConnectorRegistry`, and `TwoTierLatentVault`.
- **Writes:** Appends sanitized JSONL record to `RCG 1` `falsified_rcg_nodes.jsonl.gz`; registers/updates `falsifies` / `falsified_by` edge in `ActiveRCGCircuit` (`status="falsified"`); sets `WarmHeader.falsified = True` and `DeepStackEntry.falsified = True` in `TwoTierLatentVault`; recomputes `key_sig64`; clamps `attention_gain_v1` `log_gain <= 0.0` and excludes handles from `build_certainty_gated_kv_plan`.

## algorithm_and_branching

1. **Lexical Sanitization & `RCG 1` Archive Write:** Sanitize text fields via `rcg_ee._sanitize_for_rcg`, stamp `archived_at_ts = time.time()`, and append deterministic `json.dumps(..., sort_keys=True) + "\n"` to `falsified_archive_dir / "falsified_rcg_nodes.jsonl.gz"` via `gzip.open(..., "ab")`.
2. **Vault Falsification (`TwoTierLatentVault` & `EpistemicRCGAdapter`):** Look up `hdr = vault.headers.get(node_id)`. Check `has_sacred_rung0`; for every `h_hash` in `hdr.stack_entry_hashes`, mark `ent.falsified = True` if `not ent.verified_rung0`. If `not has_sacred_rung0`, set `hdr.falsified = True`; else set `rung0_protected = True`. Call `vault.recompute_key_sig64(node_id, rollup_super_node=True)` and `vault.persist()`.
3. **Circuit & Connector Binding:** Bind `falsified_by` (`edge_type="falsifies"`, archetype `falsifies_candidate`) from `falsifier_node_id` to `node_id` in `RCGConnectorRegistry` / `ActiveRCGCircuit`, and set `circuit.headers[node_id].status = "falsified"` (unless `is_sacred_rung0`).
4. **KV Gain Zeroing (`attention_gain_v1`):** Call `certainty_to_attention_gain(..., falsified=True)` so `log_gain <= 0.0`, and verify `build_certainty_gated_kv_plan(..., exclude_falsified=True)` places the node's handles in `excluded_falsified` (never `ordered_latent_ids`).

## edge_cases_and_invariants

- **Sacred `Rung 0` Protection:** A node carrying an active `verified_rung0` entry cannot have `hdr.falsified` or its `Rung 0` entry falsified; the attempt returns `rung0_protected=True` and leaves sacred `Rung 0` bedrock intact.
- **Disk & Memory Atomic Persistence:** `vault.persist()` + gzipped append guarantee archived falsifications survive across runs and can be inspected via `read_falsified_archive(branch=...)`.
- **Zero Positive-Gain Leak:** `recompute_key_sig64` skips `ent.falsified` and `sh.falsified`, and `pyramid_zoom` skips `hdr.status == "falsified"` unless `hdr.is_sacred_rung0`.

## design

```yaml
decorator: null
inputs:
  - name: node_id
    type: str
  - name: falsifying_witness
    type: str
  - name: falsifier_node_id
    type: str
    default: ""
  - name: circuit
    type: Optional[ActiveRCGCircuit]
    default: null
  - name: vault
    type: Optional[TwoTierLatentVault]
    default: null
  - name: epistemic_engine
    type: Optional[RCGEpistemicEngine]
    default: null
  - name: connector_registry
    type: Optional[RCGConnectorRegistry]
    default: null
  - name: wrong_code_or_hypothesis
    type: str
    default: ""
  - name: knowably_isnt_violated
    type: str
    default: ""
outputs:
  - name: archive_receipt
    type: Dict[str, Any]
raises:
  - type: KeyError
    description: node_id is missing from vault.headers when vault is explicitly provided without prior registration
co_nodes:
  - revise_stratified_beliefs
  - certainty_to_attention_gain
sub_nodes: []
```

**Python Signature:**
```python
def archive_falsified_node(
    node_id: str,
    falsifying_witness: str,
    *,
    falsifier_node_id: str = "",
    circuit: Optional[ActiveRCGCircuit] = None,
    vault: Optional[TwoTierLatentVault] = None,
    epistemic_engine: Optional[RCGEpistemicEngine] = None,
    connector_registry: Optional[RCGConnectorRegistry] = None,
    wrong_code_or_hypothesis: str = "",
    knowably_isnt_violated: str = "",
) -> Dict[str, Any]:
```

Phase B target: `Research/pyramid_graph_model/rcg/belief_revision.py` (compat: `rcg_epistemic_engine.py`, `epistemic_rcg_adapter.py`, `active_rcg_circuit.py`).
