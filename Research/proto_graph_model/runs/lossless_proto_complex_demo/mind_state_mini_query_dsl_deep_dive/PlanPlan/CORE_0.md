---
id: 0_proto_mini_query_dsl
level: 0
status: settled
settled_by: node_design
designation: code (module)
node:
    name: proto_mini_query_dsl
    path: PlanPlan/CORE_0.md
super_node: null
sub_nodes:
    - name: tokenize_query
      path: node_0_0_tokenize_query/CORE_0_0_tokenize_query.md
    - name: evaluate_query
      path: node_0_1_evaluate_query/CORE_0_1_evaluate_query.md
---

# CORE 0 — proto_mini_query_dsl

## metadata

- **id:** 0_proto_mini_query_dsl
- **level:** 0
- **status:** settled
- **designation:** code (module)
- **latent_id:** latent://L_02019

## super_node

*(none — tree root)*

## sub_nodes

- [tokenize_query](node_0_0_tokenize_query/CORE_0_0_tokenize_query.md) — Tokenizes a query string into a list of tokens.
- [evaluate_query](node_0_1_evaluate_query/CORE_0_1_evaluate_query.md) — Evaluates a query by parsing, tokenizing, and executing it.

## definition

Mini Query DSL Module

## contracts

- **inputs:** Scoped inputs from latent context
- **outputs:** Scoped outputs and invariants
