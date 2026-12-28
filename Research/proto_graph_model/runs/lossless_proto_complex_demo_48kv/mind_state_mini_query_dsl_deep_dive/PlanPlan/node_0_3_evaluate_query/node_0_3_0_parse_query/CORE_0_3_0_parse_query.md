---
id: 0_3_0_parse_query
level: 2
status: settled
settled_by: node_design
designation: code (function)
node:
    name: parse_query
    path: PlanPlan/node_0_3_evaluate_query/node_0_3_0_parse_query/CORE_0_3_0_parse_query.md
super_node:
    name: evaluate_query
    path: ../CORE_0_3_evaluate_query.md
sub_nodes:
    - name: tokenize_query
      in_file: true
      designation: code (function)
---

# CORE 0_3_0 — parse_query

## metadata

- **id:** 0_3_0_parse_query
- **level:** 2
- **status:** settled
- **designation:** code (function)
- **latent_id:** latent://L_02138

## super_node

- [evaluate_query](../CORE_0_3_evaluate_query.md)

## sub_nodes

- `tokenize_query` `tokenize_query(query: str) -> list[tuple[str, object]]` *(in_file, code (function))* — function `tokenize_query` inside `parse_query`

## definition

function `parse_query`

## contracts

- **inputs:** query: str
- **outputs:** list[tuple[str, object]]
