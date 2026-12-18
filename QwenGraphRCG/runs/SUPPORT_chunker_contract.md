---
id: qwen_graph_rcg.chunker_rcg.support.chunker_contract
---

# SUPPORT — chunker_contract

AST-extracted masked design contract for `chunker.py` (Python standard library only: `hashlib`, `random`, `time`; zero third-party dependencies, zero implementation bodies).

## Module Purpose

Cutting a large file into pieces, so that a small change costs a small amount.

Why this exists. A file handed to git whole is stored whole when it is
above `core.bigFileThreshold` (512 MiB by default), so every version of a
large file is a full copy. Below that threshold git will delta it, but
packing costs memory proportional to the file -- measured at 2.9 GB of RAM
for one 572 MB file. Cutting the file into pieces first removes both
problems at once: git sees many small blobs, identical pieces are stored
once, and nothing ever holds more than one piece in memory.

Two cut strategies. Which one is right depends on how the file changes.

fixed
    Cut every `avg_size` bytes. Limited only by disk read speed. Exactly
    right for a file whose changes overwrite in place -- a disk image, a
    virtual machine volume, a database file. Wrong for a file that has
    bytes inserted, because every cut after the insertion shifts and no
    later piece matches the previous version.

content_defined
    Cut where the data says to. A rolling hash runs over the bytes and a
    cut is made wherever its low bits are zero, so a boundary is a
    property of the content rather than of the offset. An insertion
    disturbs only the pieces it touches; the pieces after it
    re-synchronise. Costs CPU -- measure it with `benchmark` below before
    pointing it at a large tree.

## Exported Constants & Module State

- `MASK64 = (1 << 64) - 1` — 64-bit unsigned integer bitmask.
- `GEAR_SEED = 0x9E3779B97F4A7C15` — Fixed 64-bit integer seed for reproducible Gear table generation.
- `READ_BLOCK = 1 << 20` — Streaming read block size (1 MiB).
- `FIXED = "fixed"` — Strategy identifier for fixed-size chunking.
- `CONTENT_DEFINED = "content_defined"` — Strategy identifier for content-defined Gear CDC chunking.
- `GEAR = gear_table()` — Module-level 256-entry 64-bit Gear lookup table initialized at import time.

## Function Signatures, Docstrings & Behavioral Contracts

### `gear_table`

- **Signature:** `def gear_table(seed=GEAR_SEED):`
- **Docstring:**
```text
One 64-bit value per possible byte, the same on every machine and run.

A fixed seed rather than os.urandom: chunk boundaries must be
reproducible, or a second run over an unchanged file would cut it
differently and store every piece again.
```
- **Contract:** Returns a deterministic `list[int]` of 256 64-bit unsigned integers generated via `random.Random(seed).getrandbits(64)` for `range(256)`.

### `mask_for_average`

- **Signature:** `def mask_for_average(avg_size):`
- **Docstring:**
```text
The hash mask whose expected run length is `avg_size` bytes.
```
- **Contract:** Computes `bits = max(1, avg_size.bit_length() - 1)` and returns `(1 << bits) - 1`.

### `iter_fixed`

- **Signature:** `def iter_fixed(handle, size):`
- **Docstring:**
```text
Yield successive `size`-byte pieces of an open binary file.
```
- **Contract:** Generator yielding successive `size`-byte `bytes` pieces read from open binary file `handle` (`handle.read(size)`) until EOF (`not piece`).

### `iter_content_defined`

- **Signature:** `def iter_content_defined(handle, min_size, avg_size, max_size):`
- **Docstring:**
```text
Yield pieces cut at boundaries chosen by the content itself.

min_size guards against a storm of tiny pieces; max_size guards against
a run of data that never satisfies the mask. The rolling hash is not
run over the first min_size bytes of a piece, because no cut may be
made there -- that skip is most of what makes this bearable in Python.
```
- **Contract:** Generator reading `READ_BLOCK` blocks from open binary file `handle`, skipping the rolling hash over the first `min_size` bytes of each piece (`rolling = 0`), updating `rolling = ((rolling << 1) + GEAR[byte]) & MASK64` byte-by-byte thereafter, yielding `bytes(buffer)` and resetting `buffer.clear(); rolling = 0` whenever `(rolling & mask) == 0` or `len(buffer) >= max_size`, and yielding any remaining trailing `bytes(buffer)` at EOF.

### `iter_pieces`

- **Signature:** `def iter_pieces(handle, strategy, min_size, avg_size, max_size):`
- **Docstring:**
```text
Dispatch to the chosen strategy.
```
- **Contract:** Dispatches `FIXED` -> `iter_fixed(handle, avg_size)` and `CONTENT_DEFINED` -> `iter_content_defined(handle, min_size, avg_size, max_size)`; otherwise raises `ValueError`.

### `piece_name`

- **Signature:** `def piece_name(piece):`
- **Docstring:**
```text
The storage name of a piece: a hash of its own bytes.

Two pieces with the same content get the same name, so storing the
second one is a no-op. This is the whole mechanism by which an
unchanged region of a large file costs nothing on a re-run.
```
- **Contract:** Returns the lowercase SHA-256 hex digest of `piece` (`hashlib.sha256(piece).hexdigest()`).

### `benchmark`

- **Signature:** `def benchmark(path, strategy, min_size, avg_size, max_size, limit_bytes=None):`
- **Docstring:**
```text
Measure one strategy on one real file. Returns a dict of measurements.

Exists because the choice of default strategy is an empirical question
about this machine, not a design opinion. `content_defined` is a
byte-at-a-time loop in Python and may be too slow to point at a large
tree; this is how that gets decided with a number.

`limit_bytes` stops after that much input so that pointing this at a
35 GB image is a bounded experiment rather than an afternoon.
```
- **Contract:** Times reading `path` in `"rb"` mode through `iter_pieces(handle, strategy, min_size, avg_size, max_size)` using `time.monotonic()`, stopping early after yielding a piece once `limit_bytes is not None and total_bytes >= limit_bytes`, and returns dict with keys `"strategy"`, `"path"`, `"bytes"`, `"pieces"`, `"seconds"` (`round(elapsed, 3)`), `"mb_per_second"` (`None` if `elapsed <= 0` else `round(total_bytes / 1048576 / elapsed, 1)`), and `"mean_piece_bytes"` (`total_bytes // pieces if pieces else 0`).
