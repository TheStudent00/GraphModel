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
    - name: QuerySyntaxError
      in_file: true
      designation: code (exception)
    - name: QueryEvalError
      in_file: true
      designation: code (exception)
    - name: tokenize_query
      path: node_0_2_tokenize_query/CORE_0_2_tokenize_query.md
    - name: evaluate_query
      path: node_0_3_evaluate_query/CORE_0_3_evaluate_query.md
---

# CORE 0 — proto_mini_query_dsl

## metadata

- **id:** 0_proto_mini_query_dsl
- **level:** 0
- **status:** settled
- **designation:** code (module)
- **latent_id:** latent://L_02174

## super_node

*(none — tree root)*

## sub_nodes

- `QuerySyntaxError` `QuerySyntaxError(message: str)` *(in_file, code (exception))* — exception `QuerySyntaxError` inside `proto_mini_query_dsl`
- `QueryEvalError` `QueryEvalError(message: str)` *(in_file, code (exception))* — exception `QueryEvalError` inside `proto_mini_query_dsl`
- [tokenize_query](node_0_2_tokenize_query/CORE_0_2_tokenize_query.md) — Tokenizes a query string into a list of token tuples.
- [evaluate_query](node_0_3_evaluate_query/CORE_0_3_evaluate_query.md) — Evaluates a query against a record

## definition

module `proto_mini_query_dsl`

## contracts

- **inputs:** Scoped inputs from latent context
- **outputs:** bool
