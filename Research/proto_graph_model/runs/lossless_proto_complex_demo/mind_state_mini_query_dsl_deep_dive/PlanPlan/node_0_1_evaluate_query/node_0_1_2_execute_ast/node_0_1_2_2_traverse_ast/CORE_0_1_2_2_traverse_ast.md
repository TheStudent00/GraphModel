---
id: 0_1_2_2_traverse_ast
level: 3
status: settled
settled_by: node_design
designation: code (function)
node:
    name: traverse_ast
    path: PlanPlan/node_0_1_evaluate_query/node_0_1_2_execute_ast/node_0_1_2_2_traverse_ast/CORE_0_1_2_2_traverse_ast.md
super_node:
    name: execute_ast
    path: ../CORE_0_1_2_execute_ast.md
sub_nodes:
    - name: visit_node
      in_file: true
      designation: code (function)
    - name: visit_children
      in_file: true
      designation: code (function)
---

# CORE 0_1_2_2 — traverse_ast

## metadata

- **id:** 0_1_2_2_traverse_ast
- **level:** 3
- **status:** settled
- **designation:** code (function)
- **latent_id:** latent://L_02037

## super_node

- [execute_ast](../CORE_0_1_2_execute_ast.md)

## sub_nodes

- `visit_node` `def visit_node(node: Node, visitor: Visitor) -> None` *(in_file, code (function))* — function `visit_node` inside `traverse_ast`
- `visit_children` `def visit_children(parent_node: Node, visitor: Visitor) -> None` *(in_file, code (function))* — function `visit_children` inside `traverse_ast`

## definition

Traverses an abstract syntax tree (AST) and applies a visitor pattern.

## contracts

- **inputs:** Scoped inputs from latent context
- **outputs:** None
