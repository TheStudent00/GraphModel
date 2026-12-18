---
id: qwen_graph_rcg.five_module_mind
level: 1
status: draft
settled_by: project-lead
supersedes: null
designation: code (module)
sub_nodes:
    - name: Pyramid
      path: node_0_4_0_Pyramid/CORE_0_4_0_Pyramid.md
    - name: Trinity
      path: node_0_4_1_Trinity/CORE_0_4_1_Trinity.md
    - name: Module
      path: node_0_4_2_Module/CORE_0_4_2_Module.md
    - name: input_module
      designation: code (instance)
      in_file: true
      abstract_node: qwen_graph_rcg.five_module_mind.Module
    - name: logistics_module
      designation: code (instance)
      in_file: true
      abstract_node: qwen_graph_rcg.five_module_mind.Module
    - name: worker_module
      designation: code (instance)
      in_file: true
      abstract_node: qwen_graph_rcg.five_module_mind.Module
    - name: lab_module
      designation: code (instance)
      in_file: true
      abstract_node: qwen_graph_rcg.five_module_mind.Module
    - name: output_module
      designation: code (instance)
      in_file: true
      abstract_node: qwen_graph_rcg.five_module_mind.Module
node:
    name: five_module_mind
    path: QwenGraphRCG/Planning/node_0_4_five_module_mind/CORE_0_4_five_module_mind.md
super_node:
    name: qwen_graph_rcg
    path: ../CORE_0.md
---

# CORE 0_4 — five_module_mind


## sub_nodes

- [Pyramid](node_0_4_0_Pyramid/CORE_0_4_0_Pyramid.md) — Paradigm 1B two-phase Section Pyramid parameterized by `(section_size, local_depth)` with stride-1 local mixing, stride-2 global halving, `1 -> 2` global downward infusion, and lower-centered `2 -> 1` local downward infusion.
- [Trinity](node_0_4_1_Trinity/CORE_0_4_1_Trinity.md) — Standardized 3-Core engine (`state`, `context`, `service`) with recurrent `private_stack`, published `public_stack`, per-Core `Pyramid`, and natural plain-language prompting.
- [Module](node_0_4_2_Module/CORE_0_4_2_Module.md) — Standardized module wrapper (`inbox`, `outbox`, `trinity`, `tool_hook`, `tick_step`) instantiated identically across all five mind modules.
- input_module — code (instance) *(in_file: true)* — `(section_size=320, local_depth=1)`: slices raw task/spec through its Paradigm 1B `Pyramid` and emits structured plain-language task request to `logistics_module`.
- logistics_module — code (instance) *(in_file: true)* — `(section_size=0, local_depth=0)`: maintains the 5-module RCG registry (`input_module`, `logistics_module`, `worker_module`, `lab_module`, `output_module`) and routes messages between modules.
- worker_module — code (instance) *(in_file: true)* — `(section_size=320, local_depth=2)`: maintains target-task RCG, runs a 2-Local + Global Paradigm 1B `Pyramid` over task sections, synthesizes/repairs Python code, and dispatches `service` verification requests to `lab_module`.
- lab_module — code (instance) *(in_file: true)* — `(section_size=256, local_depth=0)`: runs deterministic `CHECK` / unit tests (`9` `GitSpaceTime` `chunker` tests + stdlib AST check) via `tool_hook` and routes diagnostics back to `worker_module` or verified artifacts to `output_module`.
- output_module — code (instance) *(in_file: true)* — `(section_size=0, local_depth=0)`: gathers verified passing artifacts and emits the final clean artifact and run summary.

## definition

Standardized 5-Module Mind architecture (`Projects/five_module_mind/five_module_mind.py`) combining five homogeneous `Module` instances (`input_module`, `logistics_module`, `worker_module`, `lab_module`, `output_module`) with the Paradigm 1B Section Pyramid (`local_depth` stride-1 overlapping mixing + `global_depth` stride-2 halving + `2 -> 1` lower-centered local downward infusion). Verified deterministically by `CHECK_0_4_five_module_mind.py` and runnable 1-click on T4 GPU via `../../Projects/colab/QwenGraphRCG_FiveModule_1B_Colab.ipynb`.
