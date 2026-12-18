---
id: qwen_graph_rcg.pyramid_memory.support.downward_infusion
---

# SUPPORT — downward_infusion

Live downward global->local infusion produced by untuned Qwen2.5-Coder-7B-Instruct (`infuser` role) with Split-Budget Envelopes + Co-Node Exclusion Scaffold (`task=chunker`).

## 0_3_0_fixed_and_dispatch (`fm=112` + `body=201/800` tok, `prompt_n=2648`, `8.11 tok/s`, `59.9C`)

1. Owned Constants & State
- `FIXED = "fixed"`
- `CONTENT_DEFINED = "content_defined"`
- `READ_BLOCK = 1 << 20`

2. Owned Function Signatures
- `iter_fixed(handle, size):`
- `iter_pieces(handle, strategy, min_size, avg_size, max_size):`
- `piece_name(piece):`
- `benchmark(path, strategy, min_size, avg_size, max_size, limit_bytes=None):`

3. Exact Behavioral Rules & Edge Cases
- `iter_fixed` yields `size`-byte pieces from the file until EOF.
- `iter_pieces` dispatches to `iter_fixed` for `FIXED` strategy and `iter_content_defined` for `CONTENT_DEFINED` strategy.
- `piece_name` returns the lowercase SHA-256 hex digest of the piece.
- `benchmark` measures the time taken to read the file through the chosen strategy and returns a dictionary with various performance metrics.

## 0_3_1_gear_cdc (`fm=107` + `body=250/800` tok, `prompt_n=2550`, `8.38 tok/s`, `58.9C`)

1. Owned Constants & State
- `MASK64 = (1 << 64) - 1`
- `GEAR_SEED = 0x9E3779B97F4A7C15`
- `GEAR = gear_table()`

2. Owned Function Signatures
- `mask_for_average(avg_size):`
- `iter_content_defined(handle, min_size, avg_size, max_size):`

3. Exact Behavioral Rules & Edge Cases
- The `mask_for_average` function computes `bits = max(1, avg_size.bit_length() - 1)` and returns `(1 << bits) - 1`.
- The `iter_content_defined` function reads `READ_BLOCK` blocks from the open binary file `handle`, skipping the rolling hash over the first `min_size` bytes of each piece, updating `rolling = ((rolling << 1) + GEAR[byte]) & MASK64` byte-by-byte thereafter, yielding `bytes(buffer)` and resetting `buffer.clear(); rolling = 0` whenever `(rolling & mask) == 0` or `len(buffer) >= max_size`, and yielding any remaining trailing `bytes(buffer)` at EOF.
