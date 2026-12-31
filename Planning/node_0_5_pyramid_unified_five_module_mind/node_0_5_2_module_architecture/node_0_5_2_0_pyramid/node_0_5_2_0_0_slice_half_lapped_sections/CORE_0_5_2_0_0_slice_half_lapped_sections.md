---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.slice_half_lapped_sections
level: 4
status: draft
settled_by: project-lead
supersedes: null
designation: code (function)
node:
    name: slice_half_lapped_sections
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_0_slice_half_lapped_sections/CORE_0_5_2_0_0_slice_half_lapped_sections.md
super_node:
    name: pyramid
    path: ../CORE_0_5_2_0_pyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_0 — slice_half_lapped_sections

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.slice_half_lapped_sections
- **level:** 4
- **status:** draft
- **designation:** code (function)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [pyramid](../CORE_0_5_2_0_pyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Deterministically slices input specification text on line boundaries into overlapping windows (`section_size=480`, `overlap_ratio=0.5` default) without splitting identifiers mid-line unless a single line exceeds budget.

## algorithm_and_behavior

1. **Short-Circuit Guard:** If `section_size <= 0` or `len(text) <= section_size`, return `[text]` directly.
2. **Zero-Overlap Partition:** If `overlap_ratio <= 0.0`, split `text` via atomic line-preserving chunks (`max_chars=section_size`; lines longer than `max_chars` are segmented at `max_chars` strides) and pack greedily into blocks up to `section_size`, returning `[text]` if packing yields empty.
3. **50% Half-Lapped Fast Path (`abs(ratio - 0.5) < 1e-9`):**
   - Clamp `ratio = min(0.95, float(overlap_ratio))`.
   - Compute `half_size = max(1, section_size // 2)`.
   - Pack atomic line chunks into `half_blocks` targeting `half_size` characters each.
   - If `len(half_blocks) >= 2`, emit adjacent concatenated pairs `[half_blocks[i] + half_blocks[i + 1] for i in range(len(half_blocks) - 1)]`; otherwise return `[text]`.
4. **General Sliding-Stride Path (`0 < ratio < 0.95`, `ratio != 0.5`):**
   - Compute `stride = max(1, int(round(section_size * (1.0 - ratio))))`.
   - Split into atomic pieces capped at `stride`.
   - Walk `start` from `0` to `n_pieces - 1`, greedily accumulating `[start:end]` while `end == start` or `win_len + len(pieces[end]) <= section_size`.
   - Break when `end >= n_pieces`; otherwise advance `nxt` until accumulated characters reach `stride` and set `start = max(start + 1, nxt)` to guarantee monotonic termination.

## rcg_and_kv_invariants

- **Pure Deterministic Pre-Encoder:** Performs zero GPU or `Reflective Call Graph` mutations; its output list length `K` defines the exact `L0` leaf count encoded by `LosslessMultiBasisPyramid.forward`.
- **100% Character Coverage:** Every character of `text` appears in at least one emitted section, and adjacent half-lapped sections share their boundary block so cross-line rules never fall between slices.

## edge_cases_and_failure_modes

- **Empty String:** Returns `[""]` cleanly (never an empty list, preventing downstream empty-pyramid crashes).
- **Single Monster Line (`len(line) > section_size`):** Sub-sliced deterministically at `max_chars` intervals so no single `L0` encode overflows VRAM.
- **High Overlap (`overlap_ratio >= 0.95`):** Clamped to `0.95` with `start = max(start + 1, nxt)` so loops always terminate in `O(n_pieces)` steps.

## design

```yaml
inputs:
- name: text
  type: str
  description: Raw input text to slice on line boundaries.
- name: section_size
  type: int
  default: 480
  description: Target maximum character count per section window.
- name: overlap_ratio
  type: float
  default: 0.5
  description: Fraction of section overlap between consecutive windows, clamped to [0.0, 0.95].
outputs:
  name: sections
  type: List[str]
  description: Non-empty ordered list of line-aligned overlapping text sections covering 100% of input
    characters.
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::slice_half_lapped_sections`.
