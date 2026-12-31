---
id: graph_model.pyramid_unified_five_module_mind.rcg_connectors_and_active_circuit
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: rcg_connectors_and_active_circuit
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_9_rcg_connectors_and_active_circuit/CORE_0_5_9_rcg_connectors_and_active_circuit.md
super_node:
    name: pyramid_unified_five_module_mind
    path: ../CORE_0_5_pyramid_unified_five_module_mind.md
sub_nodes:
    - name: ConnectorOperatorHook
      designation: code (class)
      in_file: true
    - name: RCGConnector
      designation: code (class)
      in_file: true
    - name: ConnectorBinding
      designation: code (class)
      in_file: true
    - name: RCGConnectorRegistry
      designation: code (class)
      in_file: true
    - name: ActiveRCGCircuit
      designation: code (class)
      in_file: true
    - name: propagate_messages
      designation: code (method)
      in_file: true
    - name: project_to_active_circuit
      designation: code (method)
      in_file: true
---

# CORE 0_5_9 — rcg_connectors_and_active_circuit

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.rcg_connectors_and_active_circuit
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid_unified_five_module_mind](../CORE_0_5_pyramid_unified_five_module_mind.md)

## sub_nodes

- ConnectorOperatorHook — code (class) *(has_core: false)*
- RCGConnector — code (class) *(has_core: false)*
- ConnectorBinding — code (class) *(has_core: false)*
- RCGConnectorRegistry — code (class) *(has_core: false)*
- ActiveRCGCircuit — code (class) *(has_core: false)*
- propagate_messages — code (method) *(has_core: false)*
- project_to_active_circuit — code (method) *(has_core: false)*

## definition

Structural connector registry and active multi-hop message-passing engine (`Research/pyramid_graph_model/rcg_connectors.py` coupled with `ActiveRCGCircuit`) forming the active graph core of the **Central Active RCG Hub** alongside `two_rcg_bridge` (`[0_5_1]`) and `rcg_input_certainty` (`[0_5_6]`). Transforms the Relational Context Graph from a passive lookup store into the shared living world-model at the center of `FiveModulePyramidMind`, where shared typed relational connector archetypes (`RCGConnector`), compact endpoint bindings (`ConnectorBinding`), multi-hop `ActiveRCGCircuit` propagation (`propagate_messages` -> `circuit.received_context`), and pluggable learned operator hooks (`ConnectorOperatorHook`) unify all five modules (`M1`..`M5`) in a star/hub topology.

## central_active_rcg_architecture

1. **First-Class Shared Relational Archetypes (`RCGConnector` & `RCGConnectorRegistry`):**
   - Stores each relational connector archetype once inside `RCGConnectorRegistry` and links arbitrary graph endpoints via compact `ConnectorBinding` rows (preserving space efficiency as graph density grows) with bidirectional `project_to_active_circuit` / `import_from_active_circuit` synchronization and `RCG 1` persistence.
   - Standardizes typed directed RCG edges spanning structural hierarchy (`sub_node_of`, `co_node_of`), specification grounding (`specifies`, `data_for`), implementation coupling (`depends_on`, `shared_interface`), epistemic disagreement (`m3b_vs_m3c_conflict`), and empirical failure attribution (`blames_sub_node`, `falsified_by`).
2. **Active Multi-Hop Propagation & Reference-Only `circuit.received_context` Consumption:**
   - `ActiveRCGCircuit.propagate_messages(rounds=2, active_seed_ids=...)` propagates certainty-modulated directional messages across typed connectors from focal seed nodes into neighbor `circuit.received_context` buffers.
   - **Closing the Current Bypass via Write-Before-Send & `dereference_rcg_refs`:** Under strict reference-only RCG message passing (`RCGReferenceEnvelope`), every module writes artifacts as RCG nodes + typed `RCGConnector` edges + certainty + live 48-layer KV handles before emitting `@rcg/...` refs. Receivers dereference those refs in `O(1)` via `TwoRCGBridge.dereference_rcg_refs` (`[0_5_1]`) so propagated `circuit.received_context` is surfaced directly and actively consumed by `M3A` (`[0_5_2]`), `M3B` (`[0_5_3]`), and `M3C` (`[0_5_4]`) rather than discarded after `build_active_rcg2_context`.
3. **Three-Horizon Active RCG Roadmap (Honest Boundary Between Active, Phase-B, and Next Horizon):**
   - **Horizon 1 — Active Today in `[0_5]`:** `TwoRCGBridge` (`RCG 1` + `RCG 2` sync), `ActiveRCGCircuit` node/edge state, `RCGConnectorRegistry` shared archetypes & compact bindings, 2-round `propagate_messages`, 7-axis mechanical certainty mapped through the smooth stepping-sine continuum into `4D` KV attention gains (`attention_gain_v1`), `M4` `StratifiedMaxSAT` belief revision & falsification archiving, and the `<1 ms` front-door glossary/prior-note scanner.
   - **Horizon 2 — Wired Immediately in Phase B:** Enforcing strict reference-only `RCGReferenceEnvelope` handoffs across all `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` routes (`Write-Before-Send` + `TwoRCGBridge.dereference_rcg_refs` + `assert_reference_only_envelope`); consuming propagated `circuit.received_context` inside `M3A`, `M3B`, and `M3C`; connecting `M3C` directly to `ActiveRCGCircuit` (eliminating its glossary-only bypass); writing `M3B-vs-M3C` disagreements as explicit typed RCG conflict nodes/edges; and routing `M4` empirical blame straight to implicated `sub_nodes` along typed RCG call/dependency connectors.
   - **Horizon 3 — Next Horizon Bridged via `ConnectorOperatorHook`:** Because every inter-module message is already a first-class `@rcg/...` reference riding over typed `RCGConnector` edges, attaching `[0_0_0]` per-node learned latent translators (`node_latent_translators`), `[0_2_0]` sparse online RCG plasticity / credit routing (`sparse_subgraph_online_plasticity`), and future learned urgency/contact routing directly onto `ConnectorOperatorHook.attach_learned_operator` requires zero protocol rewrite and preserves existing `RCG 1` / `RCG 2` interfaces.

## co_node_boundaries

- **Upstream Premises:** Initial concepts, glossary terms, verbatim data nodes, and typed `M1` links populated by `lossless_trinity_pyramid` (`[0_5_0]`); structural graph refinements from `m3a_two_pass_ontology_pyramid` (`[0_5_2]`); empirical ground-truth verdicts and belief revisions from `per_node_lab_verifier` (`[0_5_5]`).
- **Co-Nodes:** Forms the three-part **Central Active RCG Hub** together with `two_rcg_bridge` (`[0_5_1]`) and `rcg_input_certainty` (`[0_5_6]`); connects upward across `graph_model` to `active_rcg_intelligence` (`[0_0]`) for learned node/connector latent translators and to `continuous_learning_and_detangling` (`[0_2]`) for sparse online RCG plasticity and credit routing.
- **Downstream Dependents:** Supplies live neighborhood graphs, typed connector edges, and propagated `circuit.received_context` symmetrically to `M2` liaisons (`[0_5_0]`), `M3A` (`[0_5_2]`), `M3B` (`[0_5_3]`), `M3C` (`[0_5_4]`), `M4` (`[0_5_5]`), `M5` (`[0_5_7]`), and the orchestrator (`[0_5_8]`).

## design

```yaml
inline:
  ConnectorOperatorHook:
    description: ConnectorOperatorHook (code (class)) defined inside rcg_connectors_and_active_circuit.
  RCGConnector:
    description: RCGConnector (code (class)) defined inside rcg_connectors_and_active_circuit.
  ConnectorBinding:
    description: ConnectorBinding (code (class)) defined inside rcg_connectors_and_active_circuit.
  RCGConnectorRegistry:
    description: RCGConnectorRegistry (code (class)) defined inside rcg_connectors_and_active_circuit.
  ActiveRCGCircuit:
    description: ActiveRCGCircuit (code (class)) defined inside rcg_connectors_and_active_circuit.
  propagate_messages:
    description: propagate_messages (code (method)) defined inside rcg_connectors_and_active_circuit.
  project_to_active_circuit:
    description: project_to_active_circuit (code (method)) defined inside rcg_connectors_and_active_circuit.
```
