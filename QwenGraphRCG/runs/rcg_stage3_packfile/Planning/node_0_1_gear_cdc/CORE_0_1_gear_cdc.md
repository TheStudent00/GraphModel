---
id: rcg_stage1_packfile.gear_cdc
level: 1
status: draft
settled_by: Stage 3 coder_module sub-node synthesis (pending Stage 4 lab_module CHECK)
supersedes: null
designation: code (module)
sub_nodes:
    - name: ChunkEntry
      in_file: true
      designation: code (class)
    - name: ManifestEntry
      in_file: true
      designation: code (class)
    - name: gear_table
      in_file: true
      designation: code (function)
    - name: mask_for_average
      in_file: true
      designation: code (function)
    - name: iter_fixed
      in_file: true
      designation: code (function)
    - name: iter_content_defined
      in_file: true
      designation: code (function)
    - name: iter_cdc
      in_file: true
      designation: code (function)
super_node:
  name: rcg_stage1_packfile
  path: ../CORE_0.md
node:
  name: gear_cdc
  path: Planning/node_0_1_gear_cdc/CORE_0_1_gear_cdc.md
---
# CORE 0_1 — gear_cdc

## sub_nodes

- ChunkEntry — code (class) *(in_file: true)*
- ManifestEntry — code (class) *(in_file: true)*
- gear_table — code (function) *(in_file: true)*
- mask_for_average — code (function) *(in_file: true)*
- iter_fixed — code (function) *(in_file: true)*
- iter_content_defined — code (function) *(in_file: true)*
- iter_cdc — code (function) *(in_file: true)*

## definition

Implement functions related to Gear-CDC chunking and iteration. (dependencies: `constants_and_types`; 7 `in_file: true` symbol leaves).

## support

- [SUPPORT_co_node_scaffold.md](SUPPORT_co_node_scaffold.md) — Owned symbols, co-node exclusions, dependencies, and factoid leaf excerpts
- [SUPPORT_slot_code.py](SUPPORT_slot_code.py) — Stage 3 AST-verified Python implementation slot
