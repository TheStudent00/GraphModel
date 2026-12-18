---
id: qwen_graph_rcg.chunker_rcg.gear_cdc.support.infused_brief
---

# SUPPORT — infused_brief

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
