---
id: proto_mini_query_dsl
level: 0
status: settled
settled_by: node_design
designation: code (module)
node:
    name: proto_mini_query_dsl
    path: PlanPlan/CORE_0.md
    repo: proto_mini_query_dsl
    remote: local://saved_module_flows/proto_mini_query_dsl
super_node: null
sub_nodes:
    - name: tokenize_query
      path: node_0_0_tokenize_query/CORE_0_0_tokenize_query.md
    - name: evaluate_query
      path: node_0_1_evaluate_query/CORE_0_1_evaluate_query.md
---

# CORE 0 — proto_mini_query_dsl

## metadata

- **id:** proto_mini_query_dsl
- **level:** 0
- **status:** settled
- **designation:** code (module)
- **settled_by:** node_design

## super_node

*(none — tree root)*

## sub_nodes

- [tokenize_query](node_0_0_tokenize_query/CORE_0_0_tokenize_query.md) — Converts a string query into a list of tokens.
- [evaluate_query](node_0_1_evaluate_query/CORE_0_1_evaluate_query.md) — Evaluates the parsed query against a given record dictionary.

## definition

Provides a simple query language for evaluating expressions against a dictionary record.

## concept_brief

The `proto_mini_query_dsl` module is designed to provide a simple query language for evaluating expressions against a dictionary record. It includes two main components: a tokenizer and an evaluator.

### Tokenizer (`tokenize_query(query: str) -> list[tuple[str, object]]`)

The `tokenize_query` function takes a string query and converts it into a list of tokens. Each token is represented as a tuple containing the token type and its value. The function handles various token types such as:

- **Parentheses & Punctuation**: `("LPAREN", "(")`, `("RPAREN", ")")`, etc.
- **Comparison Operators**: `("OP", "==")`, `("OP", "!=")`, etc.
- **String Literals**: `("STRING", <unquoted_str>)`
- **Number Literals**: `("NUMBER", int(text))`
- **Identifiers**: `("IDENT", word)`
- **Keywords**: `("BOOL", True)`, `("NULL", None)`, etc.

The tokenizer raises a `QuerySyntaxError` if the input query is empty, contains unclosed quotes, or has unrecognized characters.

### Evaluator (`evaluate_query(query, record, strict=True) -> bool`)

The `evaluate_query` function evaluates the parsed query against a given record dictionary. It supports boolean logic with short-circuiting and handles different types of expressions, including:

- **Logical Operators**: `OR`, `AND`, `NOT`
- **Comparison Operators**: `==`, `!=`, `<`, `<=`, `>`, `>=`, `IN`
- **Field Lookup**: Resolves identifiers by walking through nested dictionaries in the record.

The evaluator raises a `QueryEvalError` if the record is invalid, if there are missing fields (when `strict` is `True`), if types are incompatible, or if the query contains non-boolean atoms.

### Error Handling

- **QuerySyntaxError**: Raised for syntax issues such as empty queries, unclosed strings, bad characters, and unmatched parentheses.
- **QueryEvalError**: Raised for evaluation issues such as invalid records, missing fields, incompatible types, and non-boolean atoms.

### Usage

To use the `proto_mini_query_dsl` module, you would typically call `tokenize_query` to parse the query into tokens and then pass these tokens to `evaluate_query` along with the record to get the final boolean result.

This module provides a flexible and robust way to evaluate simple queries against structured data, making it suitable for applications that require dynamic filtering or condition checking based on user-defined queries.

## contract

- **inputs:** Task inputs and parameters specified by caller
- **outputs:** Verified Python symbols and return structures
