---
id: rcg_stage1_packfile.verify_and_diff
level: 1
status: settled
settled_by: Stage 5 output_module final settlement after Stage 4 10/10 VERDICT: PASS
supersedes: null
designation: code (module)
sub_nodes:
    - name: PackIntegrityError
      in_file: true
      designation: code (class)
    - name: verify_pack
      in_file: true
      designation: code (function)
    - name: diff_packs
      in_file: true
      designation: code (function)
super_node:
  name: rcg_stage1_packfile
  path: ../CORE_0.md
node:
  name: verify_and_diff
  path: Planning/node_0_3_verify_and_diff/CORE_0_3_verify_and_diff.md
---
# CORE 0_3 — verify_and_diff

## sub_nodes

- PackIntegrityError — code (class) *(in_file: true)*
- verify_pack — code (function) *(in_file: true)*
- diff_packs — code (function) *(in_file: true)*

## definition

Verify pack integrity and compute differences between packs. (dependencies: `pack_io`; 3 `in_file: true` symbol leaves).

## support

- [SUPPORT_co_node_scaffold.md](SUPPORT_co_node_scaffold.md) — Owned symbols, co-node exclusions, dependencies, and factoid leaf excerpts
- [SUPPORT_slot_code.py](SUPPORT_slot_code.py) — Stage 3 AST-verified Python implementation slot
