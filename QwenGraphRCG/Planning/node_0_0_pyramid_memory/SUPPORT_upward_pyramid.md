---
id: qwen_graph_rcg.pyramid_memory.support.upward_pyramid
---

# SUPPORT — upward_pyramid

Live upward local->global compression produced by untuned Qwen2.5-Coder-7B-Instruct (`compressor` role) with Split-Budget Envelopes + Frontmatter Scaffold (`task=chunker`).

## Split-Budget Token Accounting

- **Frontmatter budget (`FRONTMATTER_BUDGET_TOK`):** `120` (0 LLM tokens generated)
- **Body compression budget (`BODY_COMPRESS_BUDGET_TOK`):** `900`
- **Level 0 raw tokens:** `2965`
- **Level 1 frontmatter header tokens:** `360` | **body generated tokens:** `864` (total `1224`, ratio `2.42x`)
- **Level 2 `top_levels` frontmatter header tokens:** `113` | **body generated tokens:** `864` / `900` cap (overall ratio `3.03x`)

## Level 0 -> Level 1 Rows

### CORE_0_3_chunker_rcg.md (`raw=537` -> `fm=113` + `body=0/900` tok, `4.75x`, `0.0 tok/s`, `0C`)

```text
id: qwen_graph_rcg.chunker_rcg
level: 1 | designation: grouping | super_node: qwen_graph_rcg
sub_nodes: fixed_and_dispatch, gear_cdc
definition: Divides the pure-stdlib `Projects/chunker_engine/chunker.py` module into two focused sub-nodes (`0_3_0_fixed_and_dispatch` and `0_3_1_gear_cdc`) verified deterministically by `CHECK_0_3_chunker_rcg.py` against all 9 `GitSpaceTime/tests/test
```

[Topology Node Header — deterministic frontmatter carry-forward; 0 LLM tokens]

### CORE_0_3_0_fixed_and_dispatch.md (`raw=435` -> `fm=112` + `body=0/900` tok, `3.88x`, `0.0 tok/s`, `0C`)

```text
id: qwen_graph_rcg.chunker_rcg.fixed_and_dispatch
level: 2 | designation: grouping | super_node: chunker_rcg
owned_symbols (in_file): FIXED, CONTENT_DEFINED, READ_BLOCK, iter_fixed, iter_pieces, piece_name, benchmark
definition: Responsibility: strategy constants (`FIXED`, `CONTENT_DEFINED`), `READ_BLOCK`, fixed-size chunker (`iter_fixed`), strategy dispatcher (`iter_pieces`), SHA-256 content addressing (`piece_name`), and file throughput benchmarking (`benchmark`)
```

[Topology Node Header — deterministic frontmatter carry-forward; 0 LLM tokens]

### CORE_0_3_1_gear_cdc.md (`raw=420` -> `fm=107` + `body=0/900` tok, `3.93x`, `0.0 tok/s`, `0C`)

```text
id: qwen_graph_rcg.chunker_rcg.gear_cdc
level: 2 | designation: grouping | super_node: chunker_rcg
owned_symbols (in_file): MASK64, GEAR_SEED, GEAR, gear_table, mask_for_average, iter_content_defined
definition: Responsibility: 64-bit Gear rolling-hash constants (`MASK64`, `GEAR_SEED`, `GEAR`), deterministic table and mask builders (`gear_table`, `mask_for_average`), and...
```

[Topology Node Header — deterministic frontmatter carry-forward; 0 LLM tokens]

### SUPPORT_chunker_contract.md (`raw=1573` -> `fm=28` + `body=864/900` tok, `1.76x`, `8.66 tok/s`, `53.9C`)

```text
id: qwen_graph_rcg.chunker_rcg.support.chunker_contract
level: ? | designation: support | super_node: root
```

## Constants & Types
- `MASK64 = (1 << 64) - 1` — 64-bit unsigned integer bitmask.
- `GEAR_SEED = 0x9E3779B97F4A7C15` — Fixed 64-bit integer seed for reproducible Gear table generation.
- `READ_BLOCK = 1 << 20` — Streaming read block size (1 MiB).
- `FIXED = "fixed"` — Strategy identifier for fixed-size chunking.
- `CONTENT_DEFINED = "content_defined"` — Strategy identifier for content-defined Gear CDC chunking.
- `GEAR = gear_table()` — Module-level 256-entry 64-bit Gear lookup table initialized at import time.

## Function Signatures & Parameter Contracts
- `gear_table(seed=GEAR_SEED):` — Returns a deterministic `list[int]` of 256 64-bit unsigned integers generated via `random.Random(seed).getrandbits(64)` for `range(256)`.
- `mask_for_average(avg_size):` — Computes `bits = max(1, avg_size.bit_length() - 1)` and returns `(1 << bits) - 1`.
- `iter_fixed(handle, size):` — Generator yielding successive `size`-byte `bytes` pieces read from open binary file `handle` (`handle.read(size)`) until EOF (`not piece`).
- `iter_content_defined(handle, min_size, avg_size, max_size):` — Generator reading `READ_BLOCK` blocks from open binary file `handle`, skipping the rolling hash over the first `min_size` bytes of each piece (`rolling = 0`), updating `rolling = ((rolling << 1) + GEAR[byte]) & MASK64` byte-by-byte thereafter, yielding `bytes(buffer)` and resetting `buffer.clear(); rolling = 0` whenever `(rolling & mask) == 0` or `len(buffer) >= max_size`, and yielding any remaining trailing `bytes(buffer)` at EOF.
- `iter_pieces(handle, strategy, min_size, avg_size, max_size):` — Dispatches `FIXED` -> `iter_fixed(handle, avg_size)` and `CONTENT_DEFINED` -> `iter_content_defined(handle, min_size, avg_size, max_size)`; otherwise raises `ValueError`.
- `piece_name(piece):` — Returns the lowercase SHA-256 hex digest of `piece` (`hashlib.sha256(piece).hexdigest()`).
- `benchmark(path, strategy, min_size, avg_size, max_size, limit_bytes=None):` — Times reading `path` in `"rb"` mode through `iter_pieces(handle, strategy, min_size, avg_size, max_size)` using `time.monotonic()`, stopping early after yielding a piece once `limit_bytes is not None and total_bytes >= limit_bytes`, and returns dict with keys `"strategy"`, `"path"`, `"bytes"`, `"pieces"`, `"seconds"` (`round(elapsed, 3)`), `"mb_per_second"` (`None` if `elapsed <= 0` else `round(total_bytes / 1048576 / elapsed, 1)`), and `"mean_piece_bytes"` (`total_bytes // pieces if pieces else 0`).

## Behavioral & Edge-Case Invariants
- The `gear_table` function always returns a list of 256 64-bit unsigned integers.
- The `mask_for_average` function always returns a positive integer.
- The `iter_fixed` function yields `size`-byte pieces from the file until EOF.
- The `iter_content_defined` function yields pieces cut at boundaries chosen by the content itself, skipping the rolling hash over the first `min_size` bytes of each piece.
- The `iter_pieces` function dispatches to the chosen strategy and raises `ValueError` for invalid strategies.
- The `piece_name` function returns the lowercase SHA-256 hex digest of the piece.
- The `benchmark` function measures the time taken to read the file through the chosen strategy and returns a dictionary with various performance metrics.

## Level 1 -> Level 2 `top_levels(pyramid)` (`fm=113` + `body=864/900` tok, `8.57 tok/s`, `59.9C`)

## Constants & Types
- `MASK64 = (1 << 64) - 1` — 64-bit unsigned integer bitmask.
- `GEAR_SEED = 0x9E3779B97F4A7C15` — Fixed 64-bit integer seed for reproducible Gear table generation.
- `READ_BLOCK = 1 << 20` — Streaming read block size (1 MiB).
- `FIXED = "fixed"` — Strategy identifier for fixed-size chunking.
- `CONTENT_DEFINED = "content_defined"` — Strategy identifier for content-defined Gear CDC chunking.
- `GEAR = gear_table()` — Module-level 256-entry 64-bit Gear lookup table initialized at import time.

## Function Signatures & Parameter Contracts
- `gear_table(seed=GEAR_SEED):` — Returns a deterministic `list[int]` of 256 64-bit unsigned integers generated via `random.Random(seed).getrandbits(64)` for `range(256)`.
- `mask_for_average(avg_size):` — Computes `bits = max(1, avg_size.bit_length() - 1)` and returns `(1 << bits) - 1`.
- `iter_fixed(handle, size):` — Generator yielding successive `size`-byte `bytes` pieces read from open binary file `handle` (`handle.read(size)`) until EOF (`not piece`).
- `iter_content_defined(handle, min_size, avg_size, max_size):` — Generator reading `READ_BLOCK` blocks from open binary file `handle`, skipping the rolling hash over the first `min_size` bytes of each piece (`rolling = 0`), updating `rolling = ((rolling << 1) + GEAR[byte]) & MASK64` byte-by-byte thereafter, yielding `bytes(buffer)` and resetting `buffer.clear(); rolling = 0` whenever `(rolling & mask) == 0` or `len(buffer) >= max_size`, and yielding any remaining trailing `bytes(buffer)` at EOF.
- `iter_pieces(handle, strategy, min_size, avg_size, max_size):` — Dispatches `FIXED` -> `iter_fixed(handle, avg_size)` and `CONTENT_DEFINED` -> `iter_content_defined(handle, min_size, avg_size, max_size)`; otherwise raises `ValueError`.
- `piece_name(piece):` — Returns the lowercase SHA-256 hex digest of `piece` (`hashlib.sha256(piece).hexdigest()`).
- `benchmark(path, strategy, min_size, avg_size, max_size, limit_bytes=None):` — Times reading `path` in `"rb"` mode through `iter_pieces(handle, strategy, min_size, avg_size, max_size)` using `time.monotonic()`, stopping early after yielding a piece once `limit_bytes is not None and total_bytes >= limit_bytes`, and returns dict with keys `"strategy"`, `"path"`, `"bytes"`, `"pieces"`, `"seconds"` (`round(elapsed, 3)`), `"mb_per_second"` (`None` if `elapsed <= 0` else `round(total_bytes / 1048576 / elapsed, 1)`), and `"mean_piece_bytes"` (`total_bytes // pieces if pieces else 0`).

## Behavioral & Edge-Case Invariants
- The `gear_table` function always returns a list of 256 64-bit unsigned integers.
- The `mask_for_average` function always returns a positive integer.
- The `iter_fixed` function yields `size`-byte pieces from the file until EOF.
- The `iter_content_defined` function yields pieces cut at boundaries chosen by the content itself, skipping the rolling hash over the first `min_size` bytes of each piece.
- The `iter_pieces` function dispatches to the chosen strategy and raises `ValueError` for invalid strategies.
- The `piece_name` function returns the lowercase SHA-256 hex digest of the piece.
- The `benchmark` function measures the time taken to read the file through the chosen strategy and returns a dictionary with various performance metrics.
