---
id: gst_revlog_rcg.public_api
level: 1
status: settled
settled_by: Stage 5 output_module final settlement after Stage 4 10/10 VERDICT: PASS
supersedes: null
designation: code (module)
sub_nodes:
    - name: checkout_revision
      in_file: true
      designation: code (function)
    - name: branch_diff_lines
      in_file: true
      designation: code (function)
super_node:
  name: gst_revlog_rcg
  path: ../CORE_0.md
node:
  name: public_api
  path: Planning/node_0_3_public_api/CORE_0_3_public_api.md
---
# CORE 0_3 — public_api

## sub_nodes

- checkout_revision — code (function) *(in_file: true)*
- branch_diff_lines — code (function) *(in_file: true)*

## definition

Provides public API functions for interacting with revlogs. (dependencies: `revlog_management`; 2 `in_file: true` symbol leaves).

## support

- [SUPPORT_co_node_scaffold.md](SUPPORT_co_node_scaffold.md) — Owned symbols, co-node exclusions, dependencies, and factoid leaf excerpts
- [SUPPORT_slot_code.py](SUPPORT_slot_code.py) — Stage 3 AST-verified Python implementation slot
