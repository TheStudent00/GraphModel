---
id: graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: active_circuit
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_0_reflective_call_graph/node_0_5_0_2_active_circuit/CORE_0_5_0_2_active_circuit.md
super_node:
    name: reflective_call_graph
    path: ../CORE_0_5_0_reflective_call_graph.md
sub_nodes:
    - name: ActiveRCGCircuit
      designation: code (class)
      has_core: false
    - name: propagate_messages
      designation: code (method)
      has_core: false
    - name: project_to_active_circuit
      designation: code (method)
      has_core: false
    - name: build_active_rcg2_context
      designation: code (method)
      has_core: false
---

# CORE 0_5_0_2 — active_circuit

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.reflective_call_graph.active_circuit
- **level:** 3
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [reflective_call_graph](../CORE_0_5_0_reflective_call_graph.md)

## sub_nodes

- ActiveRCGCircuit — code (class) *(has_core: false)*
- propagate_messages — code (method) *(has_core: false)*
- project_to_active_circuit — code (method) *(has_core: false)*
- build_active_rcg2_context — code (method) *(has_core: false)*

## definition

Active multi-hop `Reflective Call Graph` (`RCG`) message-passing engine (`Research/pyramid_graph_model/rcg/active_circuit.py`; compat `rcg_connectors.py`). Elevates the `Reflective Call Graph` from a passive lookup store into the living world-model at the center of `FiveModulePyramidMind`, projecting `RCGConnectorRegistry` bindings into `ActiveRCGCircuit`, running multi-round `propagate_messages` into `circuit.received_context`, and surfacing active neighborhood context directly to `M3A`, `M3B`, and `M3C`.

## active_circuit_and_three_horizons

1. **Active Multi-Hop Propagation & Zero-Bypass `circuit.received_context` Consumption:**
   - `ActiveRCGCircuit.propagate_messages(rounds=2, active_seed_ids=...)` propagates certainty-modulated directional messages across typed connectors from focal seed nodes into neighbor `circuit.received_context` buffers.
   - `build_active_rcg2_context` executes `propagate_messages`, maps `[0_5_0_3]` 7-axis certainty into `4D` KV `attention_gain_v1` weights, and returns BOTH live `RCG 2` handles/gains AND propagated `circuit.received_context` so `M3A`, `M3B`, and `M3C` actively consume multi-hop RCG messages instead of discarding them.
2. **Three-Horizon Active `Reflective Call Graph` Map:**
   - **Horizon 1 — Active Today:** Two-RCG sync, `ActiveRCGCircuit` + `RCGConnectorRegistry`, 2-round `propagate_messages`, 7-axis certainty -> `4D` `attention_gain_v1`, `StratifiedMaxSAT` belief revision & falsification archiving, and `<1 ms` front-door scanning.
   - **Horizon 2 — Wired Immediately in Phase B:** Enforcing strict reference-only `RCGReferenceEnvelope` handoffs (`[0_5_1]`) across all `M1 <-> M2 <-> M3A/M3B/M3C/M4/M5` routes; consuming propagated `circuit.received_context` in `M3A`/`M3B`/`M3C`; connecting `M3C` directly to `ActiveRCGCircuit`; writing `M3B`-vs-`M3C` disagreements as explicit typed conflict nodes/edges; and routing `M4` blame straight to implicated `sub_nodes`.
   - **Horizon 3 — Next Horizon Bridged via `ConnectorOperatorHook`:** Plugging `[0_0_0]` learned latent translators and `[0_2_0]` sparse online plasticity onto typed `@rcg/...` connectors with zero protocol rewrite.

## co_node_boundaries

- **Upstream Premises:** Typed archetypes and compact bindings projected from `connector` (`[0_5_0_1]`); node headers and KV vault handles from `node` (`[0_5_0_0]`).
- **Co-Nodes:** Modulated by `certainty` (`[0_5_0_3]`) and revised by `belief_revision` (`[0_5_0_4]`).
- **Downstream Dependents:** Actively queried by `M2` (`[0_5_4_1]`), `M3A` (`[0_5_4_2_0]`), `M3B` (`[0_5_4_2_1]`), `M3C` (`[0_5_4_2_2]`), `M4` (`[0_5_4_3]`), and `M5` (`[0_5_4_4]`).

## design

```yaml
inline:
  ActiveRCGCircuit:
    designation: code (class)
    description: "Living multi-hop Reflective Call Graph world-model buffering typed messages, neighborhoods, and certainty-modulated context across nodes."
  propagate_messages:
    designation: code (method)
    description: "Executes certainty-modulated multi-round directional message passing across typed connectors into neighbor received_context buffers."
  project_to_active_circuit:
    designation: code (method)
    description: "Projects compact RCGConnectorRegistry bindings and archetypes into live ActiveRCGCircuit edges and synchronizes updates back."
  build_active_rcg2_context:
    designation: code (method)
    description: "Runs multi-round ActiveRCGCircuit propagation and returns both live RCG 2 KV handles/gains and propagated circuit.received_context."
```

Phase B target: `Research/pyramid_graph_model/rcg/active_circuit.py` (compat: `Research/pyramid_graph_model/rcg_connectors.py`).
