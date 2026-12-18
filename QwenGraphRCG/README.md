# QwenGraphRCG & FiveModuleMind

Recursive Context Graph (RCG) + PlanPlan memory pyramid implementation and Stage 1–5 `FiveModuleMind` pipeline traces.

## Layout

- `qwen_graph_rcg.py`: Core RCG / PlanPlan graph engine and Colab HTTP bridge client.
- `Planning/`: PlanPlan RCG specification, checklists, progress logs, and pyramid/chunker/oracle sub-trees.
- `Projects/`:
  - `colab/`: Colab trainer, 1B FiveModule notebooks, and soft-pyramid STE helpers.
  - `five_module_mind/`: `FiveModuleMind` 5-module runtime and `run_stage1..5_*_rcg_trace.py` runners.
  - `chunker_engine/`, `words_engine/`, `oracle/`: Chunker, word-table, and reverse PlanPlan oracle components.
- `runs/`:
  - `SUPPORT_multi_density_spec.md`, `SUPPORT_chunker_contract.md`: Multi-density and chunker contracts.
  - `rcg_stage{1..5}_packfile/Planning/`: Stage 1–5 PlanPlan RCG packfile trees.
  - `stage{1..5}_*_rcg_trace.json`: Stage 1–5 full RCG execution traces.
