---
id: qwen_graph_rcg.five_module_mind.Trinity.Core
level: 3
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
concrete_node:
    - id: qwen_graph_rcg.five_module_mind.Trinity.state
    - id: qwen_graph_rcg.five_module_mind.Trinity.context
    - id: qwen_graph_rcg.five_module_mind.Trinity.service
sub_nodes:
    - name: private_stack
      designation: code (attribute)
      in_file: true
    - name: public_stack
      designation: code (attribute)
      in_file: true
    - name: pyramid
      designation: code (attribute)
      in_file: true
node:
    name: Core
    path: QwenGraphRCG/Planning/node_0_4_five_module_mind/node_0_4_1_Trinity/node_0_4_1_0_Core/CORE_0_4_1_0_Core.md
super_node:
    name: Trinity
    path: ../CORE_0_4_1_Trinity.md
---

# CORE 0_4_1_0 — Core


## sub_nodes

- private_stack — code (attribute) *(in_file: true)* — Recurrent private memory list carried across ticks `t-1 -> t`.
- public_stack — code (attribute) *(in_file: true)* — Published state/invariant/service summary list visible to co-node Cores and outbound messages.
- pyramid — code (attribute) *(in_file: true)* — Dedicated `Pyramid(section_size, local_depth)` instance compressing and infusing inputs for this Core.

## definition

Uniform Core record instantiated three times inside each `Trinity` (`state`, `context`, `service`).
