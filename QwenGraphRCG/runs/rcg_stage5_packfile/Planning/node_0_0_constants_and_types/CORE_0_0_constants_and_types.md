---
id: rcg_stage1_packfile.constants_and_types
level: 1
status: settled
settled_by: Stage 5 output_module final settlement after Stage 4 10/10 VERDICT: PASS
supersedes: null
designation: code (module)
sub_nodes:
    - name: GLOBAL_ENDIAN_AND_MAGIC
      in_file: true
      designation: code (constant)
    - name: MASK64
      in_file: true
      designation: code (constant)
    - name: GEAR_SEED
      in_file: true
      designation: code (constant)
    - name: MIN_CHUNK
      in_file: true
      designation: code (constant)
    - name: AVG_CHUNK
      in_file: true
      designation: code (constant)
    - name: MAX_CHUNK
      in_file: true
      designation: code (constant)
    - name: READ_BLOCK
      in_file: true
      designation: code (constant)
    - name: FLAG_RAW
      in_file: true
      designation: code (constant)
    - name: FLAG_ZLIB
      in_file: true
      designation: code (constant)
super_node:
  name: rcg_stage1_packfile
  path: ../CORE_0.md
node:
  name: constants_and_types
  path: Planning/node_0_0_constants_and_types/CORE_0_0_constants_and_types.md
---
# CORE 0_0 — constants_and_types

## sub_nodes

- GLOBAL_ENDIAN_AND_MAGIC — code (constant) *(in_file: true)*
- MASK64 — code (constant) *(in_file: true)*
- GEAR_SEED — code (constant) *(in_file: true)*
- MIN_CHUNK — code (constant) *(in_file: true)*
- AVG_CHUNK — code (constant) *(in_file: true)*
- MAX_CHUNK — code (constant) *(in_file: true)*
- READ_BLOCK — code (constant) *(in_file: true)*
- FLAG_RAW — code (constant) *(in_file: true)*
- FLAG_ZLIB — code (constant) *(in_file: true)*

## definition

Define constants and basic types used throughout the packfile module. (dependencies: `none`; 9 `in_file: true` symbol leaves).

## support

- [SUPPORT_co_node_scaffold.md](SUPPORT_co_node_scaffold.md) — Owned symbols, co-node exclusions, dependencies, and factoid leaf excerpts
- [SUPPORT_slot_code.py](SUPPORT_slot_code.py) — Stage 3 AST-verified Python implementation slot
