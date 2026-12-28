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
      in_file: true
      designation: code (function)
    - name: evaluate_query
      in_file: true
      designation: code (function)
    - name: QuerySyntaxError
      in_file: true
      designation: code (exception)
    - name: QueryEvalError
      in_file: true
      designation: code (exception)
---

# CORE 0 — proto_mini_query_dsl

## metadata

- **id:** 0_proto_mini_query_dsl
- **level:** 0
- **status:** settled
- **designation:** code (module)
- **latent_id:** latent://L_01865

## super_node

*(none — tree root)*

## sub_nodes

- `tokenize_query` `def tokenize_query(query: str) -> List[str]` *(in_file, code (function))* — function `tokenize_query` inside `proto_mini_query_dsl`
- `evaluate_query` `def evaluate_query(tokens: List[str]) -> any` *(in_file, code (function))* — function `evaluate_query` inside `proto_mini_query_dsl`
- `QuerySyntaxError` `class QuerySyntaxError(Exception)` *(in_file, code (exception))* — exception `QuerySyntaxError` inside `proto_mini_query_dsl`
- `QueryEvalError` `class QueryEvalError(Exception)` *(in_file, code (exception))* — exception `QueryEvalError` inside `proto_mini_query_dsl`

## definition

Prototype Mini Query DSL Module

## contracts

- **inputs:** Scoped inputs from latent context
- **outputs:** Scoped outputs and invariants
