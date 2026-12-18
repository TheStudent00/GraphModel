---
id: qwen_graph_rcg.five_module_mind.Module
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
concrete_node:
    - id: qwen_graph_rcg.five_module_mind.input_module
    - id: qwen_graph_rcg.five_module_mind.logistics_module
    - id: qwen_graph_rcg.five_module_mind.worker_module
    - id: qwen_graph_rcg.five_module_mind.lab_module
    - id: qwen_graph_rcg.five_module_mind.output_module
sub_nodes:
    - name: inbox
      designation: code (attribute)
      in_file: true
    - name: outbox
      designation: code (attribute)
      in_file: true
    - name: trinity
      designation: code (attribute)
      in_file: true
      abstract_node: qwen_graph_rcg.five_module_mind.Trinity
    - name: tool_hook
      designation: code (attribute)
      in_file: true
    - name: tick_step
      designation: code (method)
      in_file: true
node:
    name: Module
    path: QwenGraphRCG/Planning/node_0_4_five_module_mind/node_0_4_2_Module/CORE_0_4_2_Module.md
super_node:
    name: five_module_mind
    path: ../CORE_0_4_five_module_mind.md
---

# CORE 0_4_2 — Module


## sub_nodes

- inbox — code (attribute) *(in_file: true)* — Queued incoming plain-language `Message` envelopes awaiting the next tick.
- outbox — code (attribute) *(in_file: true)* — Emitted outbound `Message` envelopes drained by `FiveModuleMind` router after each tick.
- trinity — code (attribute) *(in_file: true)* — Embedded `Trinity` (`state`, `context`, `service`) engine driving this module.
- tool_hook — code (attribute) *(in_file: true)* — Optional deterministic execution callback (used by `lab_module` to run AST + `9` `GitSpaceTime` `chunker` tests on candidate code).
- tick_step — code (method) *(in_file: true)* — Runs `trinity.step(...)` when `inbox` is non-empty, appends outbound `Message` envelopes to `outbox`, and clears processed `inbox` messages.

## definition

Uniform module class instantiated identically for `input_module`, `logistics_module`, `worker_module`, `lab_module`, and `output_module`, parameterized solely by `(name, role_brief, section_size, local_depth, tool_hook, initial_rcg)`.
