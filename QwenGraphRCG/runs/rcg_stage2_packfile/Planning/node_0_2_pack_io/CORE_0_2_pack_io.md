---
id: rcg_stage1_packfile.pack_io
level: 1
status: draft
settled_by: Stage 2 logistics_module sub-node partitioning
supersedes: null
designation: code (module)
sub_nodes:
    - name: write_pack
      in_file: true
      designation: code (function)
    - name: read_pack
      in_file: true
      designation: code (function)
super_node:
  name: rcg_stage1_packfile
  path: ../CORE_0.md
node:
  name: pack_io
  path: Planning/node_0_2_pack_io/CORE_0_2_pack_io.md
---
# CORE 0_2 — pack_io

## sub_nodes

- write_pack — code (function) *(in_file: true)*
- read_pack — code (function) *(in_file: true)*

## definition

Handle file I/O operations using the defined chunking and iteration methods. (dependencies: `gear_cdc`; 2 `in_file: true` symbol leaves).

## support

- [SUPPORT_co_node_scaffold.md](SUPPORT_co_node_scaffold.md) — Owned symbols, co-node exclusions, dependencies, and factoid leaf excerpts
