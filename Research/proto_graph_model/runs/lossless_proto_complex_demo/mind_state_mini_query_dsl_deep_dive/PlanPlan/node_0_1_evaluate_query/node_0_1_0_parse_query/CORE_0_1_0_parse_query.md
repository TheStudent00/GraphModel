---
id: 0_1_0_parse_query
level: 2
status: settled
settled_by: node_design
designation: code (function)
node:
    name: parse_query
    path: PlanPlan/node_0_1_evaluate_query/node_0_1_0_parse_query/CORE_0_1_0_parse_query.md
super_node:
    name: evaluate_query
    path: ../CORE_0_1_evaluate_query.md
sub_nodes:
    - name: tokenize_query
      in_file: true
      designation: code (function)
    - name: parse_tokens
      in_file: true
      designation: code (function)
---

# CORE 0_1_0 — parse_query

## metadata

- **id:** 0_1_0_parse_query
- **level:** 2
- **status:** settled
- **designation:** code (function)
- **latent_id:** latent://L_02081

## super_node

- [evaluate_query](../CORE_0_1_evaluate_query.md)

## sub_nodes

- `tokenize_query` `def tokenize_query(query: str) -> List[str]` *(in_file, code (function))* — function `tokenize_query` inside `parse_query`
- `parse_tokens` `def parse_tokens(tokens: List[str]) -> dict` *(in_file, code (function))* — function `parse_tokens` inside `parse_query`

## definition

function `parse_query`

## contracts

- **inputs:** Scoped inputs from latent context
- **outputs:** Scoped outputs and invariants
