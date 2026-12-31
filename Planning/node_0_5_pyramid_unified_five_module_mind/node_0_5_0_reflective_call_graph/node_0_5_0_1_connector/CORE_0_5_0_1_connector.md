---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: connector
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_1_connector/CORE_0_5_0_1_connector.md
super_node:
    name: reflective_call_graph
    path: ../CORE_0_5_0_reflective_call_graph.md
sub_nodes:
    - name: ConnectorOperatorHook
      designation: code (class)
      has_core: false
    - name: RCGConnector
      designation: code (class)
      has_core: false
    - name: ConnectorBinding
      designation: code (class)
      has_core: false
    - name: RCGConnectorRegistry
      designation: code (class)
      has_core: false
---

# CORE 0_5_0_1 — connector

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.connector
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reflective_call_graph](../CORE_0_5_0_reflective_call_graph.md)

## sub_nodes

- ConnectorOperatorHook — code (class) *(has_core: false)*
- RCGConnector — code (class) *(has_core: false)*
- ConnectorBinding — code (class) *(has_core: false)*
- RCGConnectorRegistry — code (class) *(has_core: false)*

## definition

Shared typed `RCG` (`Reflective Call Graph`) connector archetypes, compact endpoint bindings, and pluggable learned operator hooks (`Research/pyramid_graph_model/rcg/connector.py`; compat `rcg_connectors.py`). Stores each relational archetype once in `RCGConnectorRegistry`, binds arbitrary `@rcg/...` graph endpoints via compact `ConnectorBinding` rows, standardizes structural/specification/dependency/conflict/blame edges, and exposes `ConnectorOperatorHook` for Horizon-3 `[0_0_0]` and `[0_2_0]` learned operators with zero protocol rewrite.

## connector_archetypes_and_hooks

1. **Shared Relational Archetypes (`RCGConnector` & `RCGConnectorRegistry`):**
   - Stores each relational connector archetype once inside `RCGConnectorRegistry` and links arbitrary graph endpoints via compact `ConnectorBinding` rows (preserving space efficiency as graph density grows) with `RCG 1` persistence.
   - Standardizes typed directed `Reflective Call Graph` edges spanning structural hierarchy (`sub_node_of`, `co_node_of`), specification grounding (`specifies`, `data_for`), implementation coupling (`depends_on`, `shared_interface`), epistemic disagreement (`m3b_vs_m3c_conflict`), and empirical attribution (`blames_sub_node`, `falsified_by`).
2. **Horizon-3 Learned Operator Bridge (`ConnectorOperatorHook`):**
   - Exposes `attach_learned_operator`, `detach_learned_operator`, and `forward_latent` with identity-compatible fallback today so attaching `[0_0_0]` per-node learned latent translators (`node_latent_translators`), `[0_2_0]` sparse online RCG plasticity (`sparse_subgraph_online_plasticity`), and future learned urgency/contact routing onto existing `@rcg/...` connector references requires zero protocol rewrite.

## co_node_boundaries

- **Upstream Premises:** Connector schema invariants and `RCG 1` archive conventions from `[0_5_0_0]` (`node`) and `[0_0_1]` (`directional_relational_message_passing`).
- **Co-Nodes:** Synchronizes bidirectionally with `active_circuit` (`[0_5_0_2]`) via `project_to_active_circuit` / `import_from_active_circuit`, weights edges via `certainty` (`[0_5_0_3]`), and bridges upward to `[0_0_0]` and `[0_2_0]`.
- **Downstream Dependents:** Supplies compact typed edges consumed by `M1`..`M5` (`[0_5_4]`) and `laboratory` (`[0_5_3]`).

## design

```yaml
inline:
  ConnectorOperatorHook:
    designation: code (class)
    description: "Attaches optional learned latent translators, sparse plasticity, or urgency routing operators onto typed RCG connectors with identity fallback."
  RCGConnector:
    designation: code (class)
    description: "First-class shared relational connector archetype defining typed directed RCG edge semantics once per relation type."
  ConnectorBinding:
    designation: code (class)
    description: "Compact directed endpoint binding row linking source and target @rcg/... nodes via a shared RCGConnector archetype."
  RCGConnectorRegistry:
    designation: code (class)
    description: "Stores shared RCGConnector archetypes and compact ConnectorBinding rows with RCG 1 persistence and ActiveRCGCircuit synchronization."
```

Phase B target: `Research/pyramid_graph_model/rcg/connector.py` (compat: `Research/pyramid_graph_model/rcg_connectors.py`).
