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
      designation: code (class)
      has_core: false
    - name: activate_rcg_context
      designation: code (method)
      has_core: false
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

- ContextCore — code (class) *(has_core: false)*
- activate_rcg_context — code (method) *(has_core: false)*

## definition

The `Context` core of the `LosslessTrinity` architecture (`Research/pyramid_graph_model/module_arch/trinity/context_core.py`). Holds matched prior `Reflective Call Graph` notes, `G3`-isolated glossary handles, isolated `M1` verbatim data refs, and propagated `circuit.received_context` dormant until needed, then surfaces `4D` `attention_gain_v1`-weighted context.

## context_core_contract

1. **Dormant-Until-Needed Activation:** Prevents unrelated `co-node` context or stale prior notes from polluting `StateCore` until `activate_rcg_context` retrieves the focal node's `1`-hop neighborhood via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_0_0]`).
2. **Certainty-Weighted Surfacing:** Applies `[0_5_0_3]` 7-axis certainty `4D` `attention_gain_v1` weights so `Rung 0` witnesses and in-scope glossary definitions dominate out-of-scope or disputed priors.

## design

```yaml
inline:
  ContextCore:
    designation: code (class)
    description: "Holds matched prior RCG notes, scoped glossary handles, and circuit.received_context dormant until needed."
  activate_rcg_context:
    designation: code (method)
    description: "Activates certainty-weighted RCG 2 KV handles and propagated circuit.received_context for a target focal node."
```

Phase B target: `Research/pyramid_graph_model/module_arch/trinity/context_core.py`.
