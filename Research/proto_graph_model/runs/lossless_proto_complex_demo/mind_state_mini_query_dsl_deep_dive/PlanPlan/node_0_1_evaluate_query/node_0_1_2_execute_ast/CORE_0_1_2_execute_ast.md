---
id: 0_1_2_execute_ast
level: 2
status: settled
settled_by: node_design
designation: code (function)
node:
    name: execute_ast
    path: PlanPlan/node_0_1_evaluate_query/node_0_1_2_execute_ast/CORE_0_1_2_execute_ast.md
super_node:
    name: evaluate_query
    path: ../CORE_0_1_evaluate_query.md
sub_nodes:
    - name: evaluate_expression
      in_file: true
      designation: code (function)
    - name: handle_statement
      in_file: true
      designation: code (function)
    - name: traverse_ast
      path: node_0_1_2_2_traverse_ast/CORE_0_1_2_2_traverse_ast.md
    - name: process_node
      in_file: true
      designation: code (function)
    - name: update_environment
      in_file: true
      designation: code (function)
---

# CORE 0_1_2 — execute_ast

## metadata

- **id:** 0_1_2_execute_ast
- **level:** 2
- **status:** settled
- **designation:** code (function)
- **latent_id:** latent://L_02034

## super_node

- [evaluate_query](../CORE_0_1_evaluate_query.md)

## sub_nodes

- `evaluate_expression` `def evaluate_expression(expression: Expression, env: ExecutionEnvironment) -> Any` *(in_file, code (function))* — function `evaluate_expression` inside `execute_ast`
- `handle_statement` `def handle_statement(statement: Statement, env: ExecutionEnvironment) -> None` *(in_file, code (function))* — function `handle_statement` inside `execute_ast`
- [traverse_ast](node_0_1_2_2_traverse_ast/CORE_0_1_2_2_traverse_ast.md) — Traverses an abstract syntax tree (AST) and applies a visitor pattern.
- `process_node` `def process_node(node: ASTNode, env: ExecutionEnvironment) -> Any` *(in_file, code (function))* — function `process_node` inside `execute_ast`
- `update_environment` `def update_environment(env: ExecutionEnvironment, updates: Dict[str, Any]) -> None` *(in_file, code (function))* — function `update_environment` inside `execute_ast`

## definition

function `execute_ast`

## contracts

- **inputs:** Scoped inputs from latent context
- **outputs:** ExecutionResult
