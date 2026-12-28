---
id: 0_2_tokenize_query
level: 1
status: settled
settled_by: node_design
designation: code (function)
node:
    name: tokenize_query
    path: PlanPlan/node_0_2_tokenize_query/CORE_0_2_tokenize_query.md
super_node:
    name: proto_mini_query_dsl
    path: ../CORE_0.md
sub_nodes:
    - name: validate_query
      in_file: true
      designation: code (helper)
    - name: split_query
      in_file: true
      designation: code (helper)
    - name: process_token
      in_file: true
      designation: code (helper)
    - name: handle_special_cases
      in_file: true
      designation: code (helper)
---

# CORE 0_2 — tokenize_query

## metadata

- **id:** 0_2_tokenize_query
- **level:** 1
- **status:** settled
- **designation:** code (function)
- **latent_id:** latent://L_02132

## super_node

- [proto_mini_query_dsl](../CORE_0.md)

## sub_nodes

- `validate_query` `validate_query(query: str) -> None` *(in_file, code (helper))* — helper `validate_query` inside `tokenize_query`
- `split_query` `split_query(query: str) -> list[str]` *(in_file, code (helper))* — helper `split_query` inside `tokenize_query`
- `process_token` `process_token(token: str) -> tuple[str, object]` *(in_file, code (helper))* — helper `process_token` inside `tokenize_query`
- `handle_special_cases` `handle_special_cases(tokens: list[str]) -> list[tuple[str, object]]` *(in_file, code (helper))* — helper `handle_special_cases` inside `tokenize_query`

## definition

Tokenizes a query string into a list of token tuples.

## contracts

- **inputs:** query: str
- **outputs:** list[tuple[str, object]]
