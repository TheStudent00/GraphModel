---
id: qwen_graph_rcg.chunker_rcg.fixed_and_dispatch
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
sub_nodes:
    - name: FIXED
      designation: grouping
      in_file: true
    - name: CONTENT_DEFINED
      designation: grouping
      in_file: true
    - name: READ_BLOCK
      designation: grouping
      in_file: true
    - name: iter_fixed
      designation: grouping
      in_file: true
    - name: iter_pieces
      designation: grouping
      in_file: true
    - name: piece_name
      designation: grouping
      in_file: true
    - name: benchmark
      designation: grouping
      in_file: true
node:
    name: fixed_and_dispatch
    path: QwenGraphRCG/Planning/node_0_3_chunker_rcg/node_0_3_0_fixed_and_dispatch/CORE_0_3_0_fixed_and_dispatch.md
super_node:
    name: chunker_rcg
    path: ../CORE_0_3_chunker_rcg.md
---

# CORE 0_3_0 — fixed_and_dispatch


## sub_nodes

- FIXED — grouping *(in_file: true)*
- CONTENT_DEFINED — grouping *(in_file: true)*
- READ_BLOCK — grouping *(in_file: true)*
- iter_fixed — grouping *(in_file: true)*
- iter_pieces — grouping *(in_file: true)*
- piece_name — grouping *(in_file: true)*
- benchmark — grouping *(in_file: true)*

## definition

Responsibility: strategy constants (`FIXED`, `CONTENT_DEFINED`), `READ_BLOCK`, fixed-size chunker (`iter_fixed`), strategy dispatcher (`iter_pieces`), SHA-256 content addressing (`piece_name`), and file throughput benchmarking (`benchmark`) for `chunker.py`.

## support

- [SUPPORT_infused_brief.md](SUPPORT_infused_brief.md) — downward-infused specification brief for `fixed_and_dispatch`.
