---
id: 0_3_evaluate_query
level: 1
status: settled
settled_by: node_design
designation: code (function)
node:
    name: evaluate_query
    path: PlanPlan/node_0_3_evaluate_query/CORE_0_3_evaluate_query.md
super_node:
    name: proto_mini_query_dsl
    path: ../CORE_0.md
sub_nodes:
    - name: parse_query
      path: node_0_3_0_parse_query/CORE_0_3_0_parse_query.md
    - name: evaluate_expression
      path: node_0_3_1_evaluate_expression/CORE_0_3_1_evaluate_expression.md
---

# CORE 0_3 — evaluate_query

## metadata

- **id:** 0_3_evaluate_query
- **level:** 1
- **status:** settled
- **designation:** code (function)
- **latent_id:** latent://L_02227

## super_node

- [proto_mini_query_dsl](../CORE_0.md)

## sub_nodes

- [parse_query](node_0_3_0_parse_query/CORE_0_3_0_parse_query.md) — function `parse_query`
- [evaluate_expression](node_0_3_1_evaluate_expression/CORE_0_3_1_evaluate_expression.md) — function `evaluate_expression`

## definition

Evaluates a query against a record

## contracts

- **inputs:** Scoped inputs from latent context
- **outputs:** bool
