---
id: qwen_graph_rcg.five_module_mind.Pyramid
level: 2
status: draft
settled_by: project-lead
supersedes: null
designation: code (class)
sub_nodes:
    - name: section_size
      designation: code (attribute)
      in_file: true
    - name: local_depth
      designation: code (attribute)
      in_file: true
    - name: local_mixer
      designation: code (method)
      in_file: true
    - name: global_mixer
      designation: code (method)
      in_file: true
    - name: global_infuser
      designation: code (method)
      in_file: true
    - name: local_infuser
      designation: code (method)
      in_file: true
    - name: forward
      designation: code (method)
      in_file: true
node:
    name: Pyramid
    path: QwenGraphRCG/Planning/node_0_4_five_module_mind/node_0_4_0_Pyramid/CORE_0_4_0_Pyramid.md
super_node:
    name: five_module_mind
    path: ../CORE_0_4_five_module_mind.md
---

# CORE 0_4_0 — Pyramid


## sub_nodes

- section_size — code (attribute) *(in_file: true)* — Maximum character span per base section (`<= 0` selects single-section pass-through with `d = 0, g = 0`).
- local_depth — code (attribute) *(in_file: true)* — Number of stride-1 overlapping local layers (`d = min(local_depth, max(0, K - 1))`).
- local_mixer — code (method) *(in_file: true)* — Way-up stride-1 overlapping combiner mapping adjacent sections `(local_up[l-1][i], local_up[l-1][i+1]) -> local_up[l][i]` (`K -> K-1 -> ... -> K-d`).
- global_mixer — code (method) *(in_file: true)* — Way-up stride-2 halving combiner mapping `(global_up[l-1][2i], global_up[l-1][2i+1]) -> global_up[l][i]` (carrying any odd trailing node cleanly) up to the `Apex`.
- global_infuser — code (method) *(in_file: true)* — Way-down `1 -> 2` triple infuser `(upper_down, left_up, right_up) -> (left_down, right_down)` across global layers.
- local_infuser — code (method) *(in_file: true)* — Way-down Paradigm 1B `2 -> 1` lower-centered infuser where each lower section `i` reads its covering downward nodes above (`(above[i-1], above[i])` for `0 < i < M`, `above[0]` at left edge `i == 0`, `above[M-1]` at right edge `i == M`) plus its stored upward `local_up[l-1][i]` in a single call (`1` pass, `M+1` calls, zero `1L/1R` duplicates).
- forward — code (method) *(in_file: true)* — Slices text via `slice_sections(text, section_size)`, executes each upward and downward layer as one parallel batch (`_run_batch` / `complete_batch`), tracks `batched_steps`, and returns `overview` (`top_levels`) plus the infused `local_down[0]` stack and telemetry.

## definition

Paradigm 1B two-phase Section Pyramid parameterized by `(section_size, local_depth)`. Ensures `len(down) == len(up)` at every local and global layer for all section counts `K >= 1` (including odd global widths) with zero duplicate lower nodes.
