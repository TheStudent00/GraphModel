---
id: graph_model.active_rcg_intelligence.directional_relational_message_passing
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
node:
    name: directional_relational_message_passing
    path: Planning/node_0_0_active_rcg_intelligence/node_0_0_1_directional_relational_message_passing/CORE_0_0_1_directional_relational_message_passing.md
super_node:
    name: active_rcg_intelligence
    path: ../CORE_0_0_active_rcg_intelligence.md
sub_nodes:
    - name: forward_premise_propagation
      designation: code (method)
      in_file: true
    - name: backward_conflict_credit_routing
      designation: code (method)
      in_file: true
    - name: conode_and_altitude_exchange
      designation: code (method)
      in_file: true
---

# CORE 0_0_1 — directional_relational_message_passing

## metadata

- **id:** graph_model.active_rcg_intelligence.directional_relational_message_passing
- **level:** 2
- **status:** draft
- **designation:** code (module)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [active_rcg_intelligence](../CORE_0_0_active_rcg_intelligence.md)

## sub_nodes

- forward_premise_propagation — code (method) *(has_core: false)*
- backward_conflict_credit_routing — code (method) *(has_core: false)*
- conode_and_altitude_exchange — code (method) *(has_core: false)*

## definition

Typed relational and directional message-passing layer (`RCGActiveSubgraphCircuit`) coupled with Coarse-to-Fine Pyramid Zoom over `WarmHeader` signatures (`cosine_sim + mismatch_tension + edge_bonus`) so deep KV payloads load only for beam-surviving `node`s. Executes `2`–`4` recurrent graph steps strictly over the `k`-hop active subgraph lit up by the current task, while triggering an Active Disambiguation Reflex (`needs_active_disambiguation` + Z3 distinguishing witness $x^*$) whenever solver version spaces remain ambiguous (`|V| > 1`) and routing `unsat_core` conflict credit without waking inactive graph regions.
