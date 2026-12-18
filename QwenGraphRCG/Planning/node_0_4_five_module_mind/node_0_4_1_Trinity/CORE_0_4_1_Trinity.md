---
id: qwen_graph_rcg.five_module_mind.Trinity
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
concrete_node:
    - id: qwen_graph_rcg.five_module_mind.Module.trinity
sub_nodes:
    - name: Core
      path: node_0_4_1_0_Core/CORE_0_4_1_0_Core.md
    - name: state
      designation: code (attribute)
      in_file: true
      abstract_node: qwen_graph_rcg.five_module_mind.Trinity.Core
    - name: context
      designation: code (attribute)
      in_file: true
      abstract_node: qwen_graph_rcg.five_module_mind.Trinity.Core
    - name: service
      designation: code (attribute)
      in_file: true
      abstract_node: qwen_graph_rcg.five_module_mind.Trinity.Core
    - name: step
      designation: code (method)
      in_file: true
node:
    name: Trinity
    path: QwenGraphRCG/Planning/node_0_4_five_module_mind/node_0_4_1_Trinity/CORE_0_4_1_Trinity.md
super_node:
    name: five_module_mind
    path: ../CORE_0_4_five_module_mind.md
---

# CORE 0_4_1 — Trinity


## sub_nodes

- [Core](node_0_4_1_0_Core/CORE_0_4_1_0_Core.md) — Individual Core holding `private_stack`, `public_stack`, and its own `Pyramid(section_size, local_depth)`.
- state — code (attribute) *(in_file: true)* — `Core` maintaining module facts and the module's Reflective Call Graph (`RCG`: responsibilities, component addresses, active state).
- context — code (attribute) *(in_file: true)* — `Core` integrating co-node Core stacks (`t-1`) and incoming `state`/`context` messages into crisp situational invariants and constraints.
- service — code (attribute) *(in_file: true)* — `Core` reading `overview` plus infused `local_down[0]` section stack, performing section-aware synthesis/routing/verification, and emitting plain-language outbound `Message` envelopes.
- step — code (method) *(in_file: true)* — Executes one synchronous `(state -> context -> service)` Trinity tick using natural plain-language prompts (avoiding brittle JSON schema traps on untuned 7B models).

## definition

Standardized 3-Core cognitive engine inside every `Module`. State and Context Cores may run lightweight `local_depth=0`, while payload-heavy Service Cores (e.g. `input_module`, `worker_module`) run `local_depth >= 1` plus automatic global halving.
