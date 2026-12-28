---
id: 0_3_1_0_evaluate_and_expr
level: 3
status: settled
settled_by: node_design
designation: code (function)
node:
    name: evaluate_and_expr
    path: PlanPlan/node_0_3_evaluate_query/node_0_3_1_evaluate_expression/node_0_3_1_0_evaluate_and_expr/CORE_0_3_1_0_evaluate_and_expr.md
super_node:
    name: evaluate_expression
    path: ../CORE_0_3_1_evaluate_expression.md
sub_nodes:
    - name: evaluate_expr
      in_file: true
      designation: code (function)
---

# CORE 0_3_1_0 — evaluate_and_expr

## metadata

- **id:** 0_3_1_0_evaluate_and_expr
- **level:** 3
- **status:** settled
- **designation:** code (function)
- **latent_id:** latent://L_02141

## super_node

- [evaluate_expression](../CORE_0_3_1_evaluate_expression.md)

## sub_nodes

- `evaluate_expr` `evaluate_expr(expr: list[tuple[str, object]], record: dict, strict: bool) -> bool` *(in_file, code (function))* — function `evaluate_expr` inside `evaluate_and_expr`

## definition

function `evaluate_and_expr`

## contracts

- **inputs:** Scoped inputs from latent context
- **outputs:** bool
