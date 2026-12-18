---
id: gst_revlog_rcg.core_data_validation
level: 1
status: settled
settled_by: Stage 5 output_module final settlement after Stage 4 10/10 VERDICT: PASS
supersedes: null
designation: code (module)
sub_nodes:
    - name: REVLOG_MAGIC
      in_file: true
      designation: code (constant)
    - name: INDEX_ENTRY_STRUCT
      in_file: true
      designation: code (constant)
    - name: NULL_REV
      in_file: true
      designation: code (constant)
    - name: RevlogIntegrityError
      in_file: true
      designation: code (class)
    - name: KIND_SNAPSHOT
      in_file: true
      designation: code (constant)
super_node:
  name: gst_revlog_rcg
  path: ../CORE_0.md
node:
  name: core_data_validation
  path: Planning/node_0_0_core_data_validation/CORE_0_0_core_data_validation.md
---
# CORE 0_0 — core_data_validation

## sub_nodes

- REVLOG_MAGIC — code (constant) *(in_file: true)*
- INDEX_ENTRY_STRUCT — code (constant) *(in_file: true)*
- NULL_REV — code (constant) *(in_file: true)*
- RevlogIntegrityError — code (class) *(in_file: true)*
- KIND_SNAPSHOT — code (constant) *(in_file: true)*

## definition

Handles fundamental data structures and validation checks. (dependencies: `none`; 5 `in_file: true` symbol leaves).

## support

- [SUPPORT_co_node_scaffold.md](SUPPORT_co_node_scaffold.md) — Owned symbols, co-node exclusions, dependencies, and factoid leaf excerpts
- [SUPPORT_slot_code.py](SUPPORT_slot_code.py) — Stage 3 AST-verified Python implementation slot
