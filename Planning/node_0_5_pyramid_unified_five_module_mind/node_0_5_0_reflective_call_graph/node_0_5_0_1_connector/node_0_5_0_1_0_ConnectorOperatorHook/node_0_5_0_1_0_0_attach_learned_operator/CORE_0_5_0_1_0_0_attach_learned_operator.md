---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.attach_learned_operator
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: attach_learned_operator
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/node_0_5_0_1_0_ConnectorOperatorHook/node_0_5_0_1_0_0_attach_learned_operator/CORE_0_5_0_1_0_0_attach_learned_operator.md
super_node:
    name: ConnectorOperatorHook
    path: ../CORE_0_5_0_1_0_ConnectorOperatorHook.md
sub_nodes: []
---

# CORE 0_5_0_1_0_0 — attach_learned_operator

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector.ConnectorOperatorHook.attach_learned_operator
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [ConnectorOperatorHook](../CORE_0_5_0_1_0_ConnectorOperatorHook.md)

## sub_nodes

*(none — leaf node)*

## definition

Attaches a runtime learned relational operator callable (`fn`)—such as a `[0_0_0]` per-node latent translator or `[0_2_0]` sparse online plasticity matrix—onto a shared `ConnectorOperatorHook` slot with metadata (`weight_ref`, `rank`).

## rcg_reads_and_writes

- **Reads:** Existing `self.mode`, caller-supplied `fn`, `weight_ref: str = ''`, `rank: int = 8`.
- **Writes:** Mutates `self._custom_fn = fn`, `self.weight_ref = str(weight_ref)`, `self.rank = int(rank)`, and transitions `self.mode` to `'learned_operator'` when `self.mode == 'scalar_gain'`.

## algorithm_and_branching

1. Assign `self._custom_fn = fn`.
2. Coerce and store `self.weight_ref = str(weight_ref)` and `self.rank = int(rank)`.
3. Branch: if `self.mode == 'scalar_gain'`, set `self.mode = 'learned_operator'`; otherwise preserve an explicit custom mode (e.g. `'residual_blend'`) while still allowing `_custom_fn` dispatch.

## edge_cases_and_invariants

- Calling `attach_learned_operator` on an archetype updates every `ConnectorBinding` referencing that archetype's `@rcg/connector/<slug>` ID immediately without touching any binding row.
- `rank` is coerced with `int(rank)` and `weight_ref` with `str(weight_ref)` so `to_dict()` always stays JSON-serializable.

## design

```yaml
inputs:
  - name: "fn"
    type: "Callable[..., List[float]]"
  - name: "weight_ref"
    type: "str"
    default: ""
  - name: "rank"
    type: "int"
    default: 8
outputs:
  - name: "return"
    type: "None"
```

```python
def attach_learned_operator(
    self,
    fn: Callable[..., List[float]],
    weight_ref: str = "",
    rank: int = 8,
) -> None:
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py (compat: Research/pyramid_graph_model/rcg_connectors.py)`.
