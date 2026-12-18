---
id: qwen_graph_rcg.words_rcg
level: 1
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
sub_nodes:
    - name: shapes_and_loader
      path: node_0_1_0_shapes_and_loader/CORE_0_1_0_shapes_and_loader.md
    - name: table_and_identifier
      path: node_0_1_1_table_and_identifier/CORE_0_1_1_table_and_identifier.md
node:
    name: words_rcg
    path: QwenGraphRCG/Planning/node_0_1_words_rcg/CORE_0_1_words_rcg.md
super_node:
    name: qwen_graph_rcg
    path: ../CORE_0.md
---

# CORE 0_1 — words_rcg


## sub_nodes

- [shapes_and_loader](node_0_1_0_shapes_and_loader/CORE_0_1_0_shapes_and_loader.md) — Responsibility: shared data-shape classes and dynamic language-adapter loader for the language-agnostic `parts/words` module.
- [table_and_identifier](node_0_1_1_table_and_identifier/CORE_0_1_1_table_and_identifier.md) — Responsibility: language-agnostic word-table builder and program word identifier functions for `parts/words`.

## definition

Divides the language-agnostic `parts/words.py` engine into two focused sub-nodes verified deterministically by `CHECK_0_1_words_rcg.py` (`Laboratory.fixed_test`).

## support

- [SUPPORT_trinity_trace.md](SUPPORT_trinity_trace.md) — live three-Qwen Trinity (`state`, `context`, `service`) and `CHECK_0_1_words_rcg.py` execution log.
