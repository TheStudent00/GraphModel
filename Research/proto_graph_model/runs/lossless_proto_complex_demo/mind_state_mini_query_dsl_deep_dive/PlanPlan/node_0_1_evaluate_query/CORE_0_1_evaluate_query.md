---
id: 0_1_evaluate_query
level: 1
status: settled
settled_by: node_design
designation: code (function)
node:
    name: evaluate_query
    path: PlanPlan/node_0_1_evaluate_query/CORE_0_1_evaluate_query.md
super_node:
    name: proto_mini_query_dsl
    path: ../CORE_0.md
sub_nodes:
    - name: parse_query
      path: node_0_1_0_parse_query/CORE_0_1_0_parse_query.md
    - name: tokenize_query
      path: node_0_1_1_tokenize_query/CORE_0_1_1_tokenize_query.md
    - name: execute_ast
      path: node_0_1_2_execute_ast/CORE_0_1_2_execute_ast.md
    - name: evaluate_expression
      in_file: true
      designation: code (function)
---

# CORE 0_1 — evaluate_query

## metadata

- **id:** 0_1_evaluate_query
- **level:** 1
- **status:** settled
- **designation:** code (function)
- **latent_id:** latent://L_02025

## super_node

- [proto_mini_query_dsl](../CORE_0.md)

## sub_nodes

- [parse_query](node_0_1_0_parse_query/CORE_0_1_0_parse_query.md) — function `parse_query`
- [tokenize_query](node_0_1_1_tokenize_query/CORE_0_1_1_tokenize_query.md) — Tokenizes a query string into a list of tokens.
- [execute_ast](node_0_1_2_execute_ast/CORE_0_1_2_execute_ast.md) — function `execute_ast`
- `evaluate_expression` *(in_file, code (function))* — Evaluates a mathematical expression string

## definition

Evaluates a query by parsing, tokenizing, and executing it.

## contracts

- **inputs:** Scoped inputs from latent context
- **outputs:** Scoped outputs and invariants
