---
id: qwen_graph_rcg
level: 0
status: draft
settled_by: project-lead
supersedes: null
designation: grouping
sub_nodes:
    - name: pyramid_memory
      path: node_0_0_pyramid_memory/CORE_0_0_pyramid_memory.md
    - name: words_rcg
      path: node_0_1_words_rcg/CORE_0_1_words_rcg.md
    - name: training_and_oracle
      path: node_0_2_training_and_oracle/CORE_0_2_training_and_oracle.md
    - name: chunker_rcg
      path: node_0_3_chunker_rcg/CORE_0_3_chunker_rcg.md
    - name: five_module_mind
      path: node_0_4_five_module_mind/CORE_0_4_five_module_mind.md
    - name: pyramid_3d_and_complexity_basis
      path: node_0_5_pyramid_3d_and_complexity_basis/CORE_0_5_pyramid_3d_and_complexity_basis.md
super_node: null
node:
    name: qwen_graph_rcg
    path: QwenGraphRCG/Planning/CORE_0.md
    repo: GraphModel
---

# CORE 0 — qwen_graph_rcg


## sub_nodes

- [pyramid_memory](node_0_0_pyramid_memory/CORE_0_0_pyramid_memory.md) — Holds the live upward local-to-global compression (`SUPPORT_upward_pyramid.md`) and downward global-to-local infusion (`SUPPORT_downward_infusion.md`) artifacts produced by Qwen.
- [words_rcg](node_0_1_words_rcg/CORE_0_1_words_rcg.md) — Divides the language-agnostic `parts/words.py` engine into two focused sub-nodes verified deterministically by `CHECK_0_1_words_rcg.py` (`Laboratory.fixed_test`).
- [training_and_oracle](node_0_2_training_and_oracle/CORE_0_2_training_and_oracle.md) — Links the PlanPlan reverse-synthesizing oracle (`../../Projects/oracle/reverse_planplan_oracle.py`) and the Colab differentiable `STE` soft-token pyramid & `GRPO` LoRA trainer (`../../Projects/colab/soft_pyramid_ste.py` and `../../Projects/colab/QwenGraphRCG_Colab_Trainer.ipynb`).
- [chunker_rcg](node_0_3_chunker_rcg/CORE_0_3_chunker_rcg.md) — Divides the pure-stdlib `Projects/chunker_engine/chunker.py` module into two focused sub-nodes (`0_3_0_fixed_and_dispatch` and `0_3_1_gear_cdc`) verified deterministically by `CHECK_0_3_chunker_rcg.py` against all 9 `GitSpaceTime/tests/test_chunker.py` tests.
- [five_module_mind](node_0_4_five_module_mind/CORE_0_4_five_module_mind.md) — Standardized 5-Module Mind (`Input`, `Logistics`, `Worker`, `Lab`, `Output` instances of `Module`/`Trinity`) with Paradigm 1B Section Pyramid (`local_depth` stride-1 + `global_depth` stride-2 and lower-centered `2 -> 1` local downward infusion), executable Python package (`../../Projects/five_module_mind/five_module_mind.py`), and 1-click Colab notebook (`../../Projects/colab/QwenGraphRCG_FiveModule_1B_Colab.ipynb`).
- [pyramid_3d_and_complexity_basis](node_0_5_pyramid_3d_and_complexity_basis/CORE_0_5_pyramid_3d_and_complexity_basis.md) — Research note and empirical single-Core X-Ray on lifting the 2D Section Pyramid to a 3D Pairwise Pyramid (`O(N^2)` base -> `Upward Pyramid Collapse` -> `O(N)`), the `Complexity Fund` & `Block-3D + RCG` blind-spot rotation spectrum, and three known-optimal factoid extraction benchmarks (`../../Projects/graph_model_v2/factoid_xray_3d.py`).

## definition

Reflective Call Graph (`RCG`) workspace organizing hierarchical pyramid compression, downward infusion, three-Qwen Trinity execution, deterministic verification, and differentiable soft-token LoRA training.
