---
id: 0_1_1_tokenize_query
level: 2
status: settled
settled_by: node_design
designation: code (function)
node:
    name: tokenize_query
    path: PlanPlan/node_0_1_evaluate_query/node_0_1_1_tokenize_query/CORE_0_1_1_tokenize_query.md
super_node:
    name: evaluate_query
    path: ../CORE_0_1_evaluate_query.md
sub_nodes:
    - name: split_query_into_words
      in_file: true
      designation: code (function)
    - name: normalize_words
      in_file: true
      designation: code (function)
    - name: filter_stop_words
      in_file: true
      designation: code (function)
    - name: apply_stemming
      in_file: true
      designation: code (function)
---

# CORE 0_1_1 — tokenize_query

## metadata

- **id:** 0_1_1_tokenize_query
- **level:** 2
- **status:** settled
- **designation:** code (function)
- **latent_id:** latent://L_02029

## super_node

- [evaluate_query](../CORE_0_1_evaluate_query.md)

## sub_nodes

- `split_query_into_words` `def split_query_into_words(query: str) -> List[str]:` *(in_file, code (function))* — function `split_query_into_words` inside `tokenize_query`
- `normalize_words` `def normalize_words(words: List[str]) -> List[str]:` *(in_file, code (function))* — function `normalize_words` inside `tokenize_query`
- `filter_stop_words` `def filter_stop_words(normalized_words: List[str]) -> List[str]:` *(in_file, code (function))* — function `filter_stop_words` inside `tokenize_query`
- `apply_stemming` `def apply_stemming(filtered_words: List[str]) -> List[str]:` *(in_file, code (function))* — function `apply_stemming` inside `tokenize_query`

## definition

Tokenizes a query string into a list of tokens.

## contracts

- **inputs:** Scoped inputs from latent context
- **outputs:** Scoped outputs and invariants
