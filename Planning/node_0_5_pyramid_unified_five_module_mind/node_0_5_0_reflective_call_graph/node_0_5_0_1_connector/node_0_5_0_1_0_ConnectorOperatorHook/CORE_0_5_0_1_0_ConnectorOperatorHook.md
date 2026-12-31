---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
node:
    name: ConnectorOperatorHook
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_0_ConnectorOperatorHook/CORE_0_5_0_1_0_ConnectorOperatorHook.md
super_node:
    name: connector
    path: ../CORE_0_5_0_1_connector.md
sub_nodes:
    - name: attach_learned_operator
      path: node_0_5_0_1_0_0_attach_learned_operator/CORE_0_5_0_1_0_0_attach_learned_operator.md
    - name: detach_learned_operator
      path: node_0_5_0_1_0_1_detach_learned_operator/CORE_0_5_0_1_0_1_detach_learned_operator.md
    - name: forward_latent
      path: node_0_5_0_1_0_2_forward_latent/CORE_0_5_0_1_0_2_forward_latent.md
---

# CORE 0_5_0_1_0 — ConnectorOperatorHook

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook
- **level:** 4
- **status:** draft
- **designation:** code (class)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [connector](../CORE_0_5_0_1_connector.md)

## sub_nodes

- [attach_learned_operator](node_0_5_0_1_0_0_attach_learned_operator/CORE_0_5_0_1_0_0_attach_learned_operator.md) — Attaches a runtime learned relational operator callable (`fn`)—such as a `[0_0_0]` per-node latent translator or `[0_2_0]` sparse online plasticity matrix—onto a shared `ConnectorOperatorHook` slot with metadata (`weight_ref`, `rank`).
- [detach_learned_operator](node_0_5_0_1_0_1_detach_learned_operator/CORE_0_5_0_1_0_1_detach_learned_operator.md) — Detaches any runtime learned callable (`_custom_fn = None`) from the shared `ConnectorOperatorHook` while preserving serializable provenance metadata (`weight_ref`, `rank`) and restoring zero-parameter `scalar_gain` transport.
- [forward_latent](node_0_5_0_1_0_2_forward_latent/CORE_0_5_0_1_0_2_forward_latent.md) — Transports a source latent vector `src_vec` (optionally conditioned on `dst_vec`, `binding_weight`, and `attention_gain`) across a shared `RCGConnector` archetype using either an attached `_custom_fn`, `residual_blend` interpolation, or `scalar_gain` multiplication.

## definition

Serialization-safe `@dataclass` operator slot attached to each `RCGConnector.operator_slot`. Supports zero-parameter `scalar_gain` (`default_gain=1.0`), `residual_blend`, and Horizon-3 `learned_operator` (`_custom_fn`) weights (`rank`, `weight_ref`) shared across every `ConnectorBinding` referencing the owning `@rcg/connector/<slug>` archetype. Includes `to_dict()` / `from_dict()` JSON serialization that excludes runtime callables.

## rcg_reads_and_writes

- **Reads:** Connector `mode`, `default_gain`, `rank`, `weight_ref`, optional `_custom_fn`, plus runtime `src_vec`, `dst_vec`, `binding_weight`, and `attention_gain` during latent message transport.
- **Writes:** Mutates `_custom_fn`, `weight_ref`, `rank`, and `mode` on attach/detach; emits deterministic `to_dict()` metadata (`mode`, `default_gain`, `rank`, `weight_ref`) for `RCG 1` persistence.

## algorithm_and_branching

1. Construct with defaults `mode='scalar_gain'`, `default_gain=1.0`, `rank=0`, `weight_ref=''`, `_custom_fn=None` (`field(default=None, repr=False, compare=False)`).
2. `attach_learned_operator(fn, weight_ref='', rank=8)` binds `_custom_fn`, updates `weight_ref`/`rank`, and switches `mode` from `'scalar_gain'` to `'learned_operator'`.
3. `detach_learned_operator()` sets `_custom_fn = None` and reverts `'learned_operator'` -> `'scalar_gain'`.
4. `forward_latent(...)` dispatches `_custom_fn` if non-None, else `residual_blend` if enabled and `dst_vec` is given, else `scalar_gain` (`eff_gain * s`), rounding outputs to 6 decimal places.
5. `to_dict()` returns JSON-safe `{mode, default_gain, rank, weight_ref}` (omitting `_custom_fn`); `from_dict(data)` restores those 4 fields with defaults `('scalar_gain', 1.0, 0, '')`.

## edge_cases_and_invariants

- **Serialization Purity:** `_custom_fn` is marked `repr=False, compare=False` and omitted by `to_dict()`, guaranteeing `json.dumps` never fails on runtime closures or PyTorch modules.
- **Shared Archetype Semantics:** Because `ConnectorOperatorHook` lives on `RCGConnector` rather than `ConnectorBinding`, attaching one operator upgrades every edge instance of that archetype in `O(1)`.
- **Zero-Param Fallback:** When `_custom_fn is None`, `forward_latent` remains deterministic and pure-Python.

## design

```yaml
decorator: "dataclass"
bases: []
inputs:
  - name: "mode"
    type: "str"
    default: "scalar_gain"
  - name: "default_gain"
    type: "float"
    default: 1.0
  - name: "rank"
    type: "int"
    default: 0
  - name: "weight_ref"
    type: "str"
    default: ""
  - name: "_custom_fn"
    type: "Optional[Callable[..., List[float]]]"
    default: null
outputs:
  - name: "to_dict"
    type: "Dict[str, Any]"
  - name: "from_dict"
    type: "ConnectorOperatorHook"
sub_nodes:
  - attach_learned_operator
  - detach_learned_operator
  - forward_latent
```

```python
@dataclass
class ConnectorOperatorHook:
    mode: str = "scalar_gain"
    default_gain: float = 1.0
    rank: int = 0
    weight_ref: str = ""
    _custom_fn: Optional[Callable[..., List[float]]] = field(default=None, repr=False, compare=False)
    def to_dict(self) -> Dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConnectorOperatorHook": ...
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
