---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: context_core
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_2_trinity/node_0_5_2_2_1_context_core/CORE_0_5_2_2_1_context_core.md
super_node:
    name: trinity
    path: ../CORE_0_5_2_2_trinity.md
sub_nodes:
    - name: ContextCore
      path: node_0_5_2_2_1_0_ContextCore/CORE_0_5_2_2_1_0_ContextCore.md
---

# CORE 0_5_2_2_1 — context_core

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.trinity.context_core
- **level:** 4
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [trinity](../CORE_0_5_2_2_trinity.md)

## sub_nodes

- [ContextCore](node_0_5_2_2_1_0_ContextCore/CORE_0_5_2_2_1_0_ContextCore.md) — Dormant-until-needed context subclass of `LosslessCore` (`local_depth=0`, `pyramid_basis='2d'`) that gates context pyramid execution via `should_activate` and surfaces certainty-weighted RCG neighborhoods and `circuit.received_context`.

## definition

The `Context` core of the `LosslessTrinity` architecture (`Research/pyramid_graph_model/module_arch/trinity/context_core.py`; compat `lossless_trinity_pyramid.py`). Holds matched prior `Reflective Call Graph` notes, `G3`-isolated glossary handles, isolated `M1` verbatim data refs, and propagated `circuit.received_context` dormant until needed, then surfaces `4D` `attention_gain_v1`-weighted KV context.

## context_core_contract

1. **Dormant-Until-Needed Activation (`should_activate`):** Stays completely dormant (`0` GPU calls) when no prior notes, `circuit.received_context`, open conflict refs, or focal RCG neighborhood handles require surfacing—preventing unrelated context from polluting `StateCore` or wasting GPU cycles.
2. **Certainty-Weighted Surfacing (`activate_rcg_context`):** Dereferences the focal node's `1`-hop neighborhood and `circuit.received_context` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`) and applies `[0_5_0_3]` 7-axis certainty `4D` `attention_gain_v1` weights so `Rung 0` witnesses and in-scope glossary definitions dominate stale or disputed priors.

## co_node_boundaries

- **Upstream Premises:** Inherits `LosslessCore` (`[0_5_2_1_1]`); reads `[0_5_0_0]`, `[0_5_0_2]`, and `[0_5_0_3]`.
- **Co-Nodes:** Paired with `StateCore` (`[0_5_2_2_0]`) and `ServiceCore` (`[0_5_2_2_2]`) inside `LosslessTrinity`.
- **Downstream Dependents:** Supplies certainty-weighted context KV handles and `attention_gains` to `ServiceCore.execute_service_step`.

## design

```yaml
sub_nodes:
- ContextCore
co_nodes:
- id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
  name: active_circuit
  contract: Provides propagated circuit.received_context and 1-hop neighborhood edges.
```

Phase B target: `Research/pyramid_graph_model/module_arch/trinity/context_core.py` (compat: `Research/pyramid_graph_model/lossless_trinity_pyramid.py`).
