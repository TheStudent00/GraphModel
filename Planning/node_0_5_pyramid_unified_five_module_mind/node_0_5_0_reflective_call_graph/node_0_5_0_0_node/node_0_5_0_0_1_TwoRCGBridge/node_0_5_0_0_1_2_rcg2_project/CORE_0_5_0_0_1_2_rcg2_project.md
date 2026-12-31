---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.rcg2_project
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: rcg2_project
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_0_node/node_0_5_0_0_1_TwoRCGBridge/node_0_5_0_0_1_2_rcg2_project/CORE_0_5_0_0_1_2_rcg2_project.md
super_node:
    name: TwoRCGBridge
    path: ../CORE_0_5_0_0_1_TwoRCGBridge.md
sub_nodes: []
---

# CORE 0_5_0_0_1_2 — rcg2_project

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.node.TwoRCGBridge.rcg2_project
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

Projects an `RCG 1` `PlanPlanNodeSpec` into a live 48-layer `RCG 2` KV latent handle and tri-coupled gain packet (canonical Phase B `rcg2_project`, compat `translate_node_to_rcg2` + `_is_handle_live`), encoding or mixing through canonical `V6` technical-brief abstraction wording (NEVER `'Summarize'`/`'Summary'`), registering `WarmHeader`, `ActiveRCGCircuit` edges, `RCGConnectorRegistry` bindings, and negative-constraint co-nodes.

## rcg_reads_and_writes

- **Reads:** `spec: PlanPlanNodeSpec`, `self._rcg2_cache[(self.model_id, self.session_epoch, content_sha)]`, `self._is_handle_live(latent_id, backend)` inspecting `backend.local_handles` and `backend.latent_store`, and `self.circuit.headers`.
- **Writes (RCG 2 Vault & Cache):** Calls `self.vault.register_node(...)` and `self.vault.encode_and_append(spec.node_id, 'rcg2_contract', canonical_text, backend, export_snapshot=True, rollup_super_node=True)`; updates `self._node_latent_ids[spec.node_id]` and `self._rcg2_cache[cache_key]`.
- **Writes (Active Circuit & Connectors):** Calls `self.circuit.register_node(...)`, `self.circuit.add_edge` (`'sub_node_of'`, `'co_node_of'`), `self.connector_registry.bind` (`'sub_node_of'`, `'produces_input_for_conode'`, `'falsifies_candidate'`), `self.vault.link_nodes(..., link_kind='co_node')`, and `self.adapter.record_negative_constraint_co_node(...)` for each `spec.negative_constraints` entry.

## algorithm_and_branching

1. **Purity & Canonical Cache Lookup:** Run `self._check_spec_purity(spec)`. Build deterministic JSON `canonical_payload` over `{node_id, name, designation, contract_signature, definition, callable_profiles, negative_constraints, diagnoses}`, hash SHA-256 -> `content_sha`, and form `cache_key = (self.model_id, self.session_epoch, content_sha)`. If `not force_reencode`, `cached` exists, and `self._is_handle_live(cached['latent_id'], backend)`, return `{**cached, 'cache_hit': True}`.
2. **Tri-Coupled Certainty & Vault Projection:** Compute `tri = tri_coupled_certainty(spec.certainty_u, alpha=self.alpha, num_rungs=self.num_rungs)` and map `spec.designation` via `_PLANPLAN_TO_CIRCUIT_DESIG` (`grouping`/`code (package)`/`code (module)` -> `super_node`; `code (class)`/`code (function)` -> `node`; `code (method)`/`code (instance)` -> `sub_node`; `co-node` -> `co_node`). Register and encode in `self.vault`.
3. **Canonical `V6` `rcg2_project` Mix-Batch:** If `(not vault_hit or not self._is_handle_live(latent_id, backend))` and `hasattr(backend, 'mix_batch')`, invoke `backend.mix_batch` with `role='rcg2_project'`, `inputs=[latent_id]`, `anchor_id=latent_id`, `max_vecs=0`, `recurrent_steps=2`, and exact `V6` instruction: `'Your core responsibility is to abstract the provided component contract into one dense higher-level technical brief. State exact rules, cross-section couplings, constants, operators, and signatures directly—never waste characters on meta-openers or historical filler, and do not write solution code.'` (zero `'Summarize'`/`'Summary'` wording).
4. **Circuit, Connector & Negative Constraint Binding:** Register `WarmHeader` in `self.circuit` (`status='solved' if spec.verified_rung0 else 'pending'`), link `sub_node_of` to `spec.super_node_id`, link `co_node_of` / `produces_input_for_conode` to `spec.co_node_ids`, and encode each negative constraint under `f'neg::{spec.node_id}::{idx}'` with `certainty_u=max(0.88, float(neg.get('certainty_u', 0.88)))` and `'falsifies_candidate'` connector binding.
5. **Return Packet:** Cache and return `{'node_id', 'latent_id', 'kv_layers', 'sig64', 'attention_gain', 'inertia', 'plasticity_shield', 'neg_latent_ids', 'cache_hit'}`.

## edge_cases_and_invariants

- **Zero Summary Jargon:** The `mix_batch` instruction strictly forbids `'Summarize'` / `'Summary'` tokens and enforces `V6` direct technical-brief wording.
- **Live Handle Verification (`_is_handle_live`):** Never returns a stale cache hit unless `latent_id` is currently live in `backend.local_handles` or `backend.latent_store`.
- **Negative Constraint Elevation:** Every negative constraint is asserted pure and clamped to at least `certainty_u >= 0.88` so broken approaches carry strong veto gain.
- **Compat Alias:** Preserves `translate_node_to_rcg2` as the compat entrypoint alongside canonical `rcg2_project`.

## design

```yaml
inputs:
  - name: spec
    type: PlanPlanNodeSpec
    kind: positional_or_keyword
    description: "RCG 1 specification record to project into live RCG 2 KV memory."
  - name: backend
    type: Any
    kind: positional_or_keyword
    description: "Latent KV backend exposing encode_batch, optional mix_batch, and local_handles/latent_store."
  - name: force_reencode
    type: bool
    default: false
    kind: positional_or_keyword
    description: "Bypass _rcg2_cache hit check and force fresh vault/backend projection."
outputs:
  name: packet
  type: Dict[str, Any]
  description: "Packet with node_id, latent_id, kv_layers, sig64, attention_gain, inertia, plasticity_shield, neg_latent_ids, and cache_hit."
raises:
  - type: ValueError
    description: "Raised by _check_spec_purity or negative-constraint purity assertion on forbidden lexical tokens."
co_nodes:
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
    name: active_circuit
    contract: "Receives WarmHeader registration and sub_node_of / co_node_of edges."
  - id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
    name: connector
    contract: "Receives typed ConnectorBinding rows for sub_node_of, produces_input_for_conode, and falsifies_candidate."
```

```python
def rcg2_project(
    self,
    spec: PlanPlanNodeSpec,
    backend: Any,
    force_reencode: bool = False,
) -> Dict[str, Any]: ...

# Compat alias in TwoRCGBridge:
def translate_node_to_rcg2(
    self,
    spec: PlanPlanNodeSpec,
    backend: Any,
    force_reencode: bool = False,
) -> Dict[str, Any]: ...

def _is_handle_live(self, latent_id: str, backend: Any) -> bool: ...
```

Phase B target: `Research/pyramid_graph_model/rcg/node.py` (compat: `Research/pyramid_graph_model/two_rcg_bridge.py`).
