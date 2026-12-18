---
id: qwen_graph_rcg.chunker_rcg.gear_cdc
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
sub_nodes:
    - name: MASK64
      designation: grouping
      in_file: true
    - name: GEAR_SEED
      designation: grouping
      in_file: true
    - name: GEAR
      designation: grouping
      in_file: true
    - name: gear_table
      designation: grouping
      in_file: true
    - name: mask_for_average
      designation: grouping
      in_file: true
    - name: iter_content_defined
      designation: grouping
      in_file: true
node:
    name: gear_cdc
    path: QwenGraphRCG/Planning/node_0_3_chunker_rcg/node_0_3_1_gear_cdc/CORE_0_3_1_gear_cdc.md
super_node:
    name: chunker_rcg
    path: ../CORE_0_3_chunker_rcg.md
---

# CORE 0_3_1 — gear_cdc


## sub_nodes

- MASK64 — grouping *(in_file: true)*
- GEAR_SEED — grouping *(in_file: true)*
- GEAR — grouping *(in_file: true)*
- gear_table — grouping *(in_file: true)*
- mask_for_average — grouping *(in_file: true)*
- iter_content_defined — grouping *(in_file: true)*

## definition

Responsibility: 64-bit Gear rolling-hash constants (`MASK64`, `GEAR_SEED`, `GEAR`), deterministic table and mask builders (`gear_table`, `mask_for_average`), and content-defined chunking (`iter_content_defined`) for `chunker.py`.

## support

- [SUPPORT_infused_brief.md](SUPPORT_infused_brief.md) — downward-infused specification brief for `gear_cdc`.
