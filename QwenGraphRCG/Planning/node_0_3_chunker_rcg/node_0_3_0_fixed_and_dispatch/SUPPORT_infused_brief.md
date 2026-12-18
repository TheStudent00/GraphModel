---
id: qwen_graph_rcg.chunker_rcg.fixed_and_dispatch.support.infused_brief
---

# SUPPORT — infused_brief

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
