---
id: qwen_graph_rcg.chunker_rcg
level: 1
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
sub_nodes:
    - name: fixed_and_dispatch
      path: node_0_3_0_fixed_and_dispatch/CORE_0_3_0_fixed_and_dispatch.md
    - name: gear_cdc
      path: node_0_3_1_gear_cdc/CORE_0_3_1_gear_cdc.md
node:
    name: chunker_rcg
    path: QwenGraphRCG/Planning/node_0_3_chunker_rcg/CORE_0_3_chunker_rcg.md
super_node:
    name: qwen_graph_rcg
    path: ../CORE_0.md
---

# CORE 0_3 — chunker_rcg


## sub_nodes

- [fixed_and_dispatch](node_0_3_0_fixed_and_dispatch/CORE_0_3_0_fixed_and_dispatch.md) — Responsibility: strategy constants (`FIXED`, `CONTENT_DEFINED`), `READ_BLOCK`, fixed-size chunker (`iter_fixed`), strategy dispatcher (`iter_pieces`), SHA-256 content addressing (`piece_name`), and file throughput benchmarking (`benchmark`) for `chunker.py`.
- [gear_cdc](node_0_3_1_gear_cdc/CORE_0_3_1_gear_cdc.md) — Responsibility: 64-bit Gear rolling-hash constants (`MASK64`, `GEAR_SEED`, `GEAR`), deterministic table and mask builders (`gear_table`, `mask_for_average`), and content-defined chunking (`iter_content_defined`) for `chunker.py`.

## definition

Divides the pure-stdlib `Projects/chunker_engine/chunker.py` module into two focused sub-nodes (`0_3_0_fixed_and_dispatch` and `0_3_1_gear_cdc`) verified deterministically by `CHECK_0_3_chunker_rcg.py` against all 9 `GitSpaceTime/tests/test_chunker.py` tests.

## support

- [SUPPORT_chunker_contract.md](SUPPORT_chunker_contract.md) — AST-extracted reverse-oracle masked specification of `chunker.py` (docstrings, constants, signatures, behavioral contracts; zero function bodies).
- [SUPPORT_trinity_trace.md](SUPPORT_trinity_trace.md) — live three-Qwen Trinity (`state`, `context`, `service`) and `CHECK_0_3_chunker_rcg.py` execution log.
