---
id: rcg_stage1_packfile.gear_cdc.support.co_node_scaffold
---
# SUPPORT — Co Node Scaffold

Sub-node `gear_cdc` (`rcg_stage1_packfile.gear_cdc`)

## Owned `in_file: true` Symbols (implement ONLY these symbols)

- `ChunkEntry`
- `ManifestEntry`
- `gear_table`
- `mask_for_average`
- `iter_fixed`
- `iter_content_defined`
- `iter_cdc`

## Co-Node Exclusion List (owned by co-nodes — import/assume from shared header, DO NOT redefine)

- `GLOBAL_ENDIAN_AND_MAGIC`
- `MASK64`
- `GEAR_SEED`
- `MIN_CHUNK`
- `AVG_CHUNK`
- `MAX_CHUNK`
- `READ_BLOCK`
- `FLAG_RAW`
- `FLAG_ZLIB`
- `write_pack`
- `read_pack`
- `PackIntegrityError`
- `verify_pack`
- `diff_packs`

## Dependencies & Liaison Brief

- **Dependencies (`DEPS`):** `constants_and_types`
- **Contract Brief:** Implement functions related to Gear-CDC chunking and iteration.

### `coder_cluster_liaison` Notes

```plaintext
SUB_NODE: constants_and_types | SYMBOLS: GLOBAL_ENDIAN_AND_MAGIC, MASK64, GEAR_SEED, MIN_CHUNK, AVG_CHUNK, MAX_CHUNK, READ_BLOCK, FLAG_RAW, FLAG_ZLIB | DEPS: none | BRIEF: Define constants and basic types used throughout the packfile module.

SUB_NODE: gear_cdc | SYMBOLS: ChunkEntry, ManifestEntry, gear_table, mask_for_average, iter_fixed, iter_content_defined, iter_cdc | DEPS: constants_and_types | BRIEF: Implement functions related to Gear-CDC chunking and iteration.

SUB_NODE: pack_io | SYMBOLS: write_pack, read_pack | DEPS: gear_cdc | BRIEF: Handle file I/O operations using the defined chunking and iteration methods.

SUB_NODE: verify_and_diff | SYMBOLS: PackIntegrityError, verify_pack, diff_packs | DEPS: pack_io | BRIEF: Verify pack integrity and compute differences between packs.

ETA_TICKS: 10
FUND_SHARE: 0%
PRIORITY: High
```

### `lab_cluster_liaison` QA Notes

### [STAFF_REPORT]

#### Summary
The `lab_cluster_liaison` module is currently active and ready to handle incoming requests. It is awaiting further instructions and has no active tasks or pending messages. The module's primary responsibility is to validate raw user input and ensure that it meets the expected format and type.

#### Scope
- Validate raw user input to ensure it meets the expected format and type.
- Ensure deterministic behavior by verifying all inputs.
- Handle communication with other modules via predefined interfaces.

#### Invariants/Dependencies
1. **No Active Tasks**: The module should not have any active tasks and should be waiting for new instructions.
2. **Communication Interfaces**: The module should communicate with other modules via predefined interfaces.
3. **Pending Messages**: There should be no pending messages or tasks to process.
4. **Commons/Raw User Input**: Any raw user input must be validated before processing.
5. **Invariant Verification**: The module must verify all inputs deterministically to prevent any unexpected behavior or errors.

#### ANSWER_CANVAS Gaps
- The `ANSWER_CANVAS` does not explicitly mention the need for validating raw user inp

### `output_cluster_liaison` Readiness Notes

### [STAFF_REPORT]

#### Summary
The `output_cluster_liaison` module is currently active and ready to handle the final packaging of deliverables from the `output_module`. It is awaiting any incoming state messages to proceed with the final packaging of deliverables. The module ensures that all documents are correctly packaged and handed over to the next stage in the delivery process, specifically to the `lab_module`.

#### Scope
- Ensure correct packaging of deliverables.
- Handover to the `lab_module`.
- Await state messages from the `logistics_module`.

#### Invariants/Dependencies
- Awaiting state messages from the `logistics_module`.
- Handover to the `lab_module` upon receiving a state message.

#### ANSWER_CANVAS Gaps
- No specific gaps identified based on the provided information.



## Matched `SUPPORT_factoid_leaves.md` Excerpts

### S0 (section_chars=1046, leaf_chars=936)

[INTSUM] GLOBAL_ENDIAN_AND_MAGIC = b"CASPK\x00\x01\x00"; GEAR_SEED = 0x9E3779B97F4A7C15; MIN_CHUNK = 4096; AVG_CHUNK = 16384; MAX_CHUNK = 65536; READ_BLOCK = 1 << 20;

=== PROJECTED_FACTOID_LEAVES ===
Historical context of workstation backups and their challenges.
Evolution towards more efficient backup methods.
Dream of a single portable binary packfile.

=== ANSWER_CANVAS ===
Preserve constants and invariants from the RIGHT side.
Compress narrative filler from the LEFT side.

### Factoid Specification Unit

**Constants and Invariants:**
- `GLOBAL_ENDIAN_AND_MAGIC`: b"CASPK\x00\x01\x00"
- `GEAR_SEED`: 0x9E3779B97F4A7C15
- `MIN_CHUNK`: 4096
- `AVG_CHUNK`: 16384
- `MAX_CHUNK`: 65536
- `READ_BLOCK`: 1 << 20

**Function Signatures:**
- `gear_table(seed: int = GEAR_SEED) -> List[int]`
- `mask_for_average(avg_size: int) -> int`
- `iter_cdc(handle, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK)`

### S1 (section_chars=1762, leaf_chars=1209)

### Global Constants and Endianness

- **GLOBAL_ENDIAN_AND_MAGIC**: b"CASPK\x00\x01\x00" (8-byte header magic)
- **GEAR_SEED**: 0x9E3779B97F4A7C15 (Seed for Gear rolling hash)
- **MIN_CHUNK**: 4096 (Minimum chunk size)
- **AVG_CHUNK**: 16384 (Average chunk size)
- **MAX_CHUNK**: 65536 (Maximum chunk size)
- **READ_BLOCK**: 1 << 20 (Block size for reading)

### Function Signatures

- **gear_table(seed: int = GEAR_SEED) -> List[int]**: Generates a deterministic gear table using the provided seed.
- **mask_for_average(avg_size: int) -> int**: Computes a mask based on the average chunk size.
- **iter_cdc(handle, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK)**: Iterates over a file handle to create content-defined chunks.

### Summary

The `cas_pack.py` module extends `chunker.py` with specific constants and functions tailored for content-addressable delta snapshot packaging. The module uses a Gear rolling hash algorithm with a fixed seed (`GEAR_SEED`) and operates within defined chunk sizes (`MIN_CHUNK`, `AVG_CHUNK`, `MAX_CHUNK`). The `iter_cdc` function reads a file handle and generates content-defined chunks, leveraging these constants and utility functions.

### S2 (section_chars=1725, leaf_chars=974)

### Global Constants and Gear Rolling Hash Table Specification

- **Global Endian and Magic**: `GLOBAL_ENDIAN_AND_MAGIC = b"CASPK\x00\x01\x00"`
- **Gear Seed**: `GEAR_SEED = 0x9E3779B97F4A7C15`
- **Minimum Chunk Size**: `MIN_CHUNK = 4096`
- **Average Chunk Size**: `AVG_CHUNK = 16384`
- **Maximum Chunk Size**: `MAX_CHUNK = 65536`
- **Read Block Size**: `READ_BLOCK = 1 << 20`

#### Functions

- **gear_table(seed: int = GEAR_SEED) -> List[int]**: Initializes `rng = random.Random(seed)` and returns `[rng.getrandbits(64) for _ in range(256)]`, producing a deterministic 256-entry 64-bit integer table.

#### Invariants

- The content-defined chunking engine uses exact 64-bit Gear rolling hash constants and streaming boundaries.
- The engine ensures that all operations are compatible with big-endian byte order using the `>Q` format specifier in `struct`.
- All calculations and data storage adhere to the constraints defined by `MIN_CHUNK`, `AVG_CHUNK`, and `MAX_CHUNK`.

### S4 (section_chars=1834, leaf_chars=673)

### [INTSUM]  
=== PROJECTED_FACTOID_LEAVES ===  
- Constants: `GEAR_SEED`, `MIN_CHUNK`, `AVG_CHUNK`, `MAX_CHUNK`, `READ_BLOCK`, `MASK64`
- Function: `iter_cdc(handle, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK)`

=== ANSWER_CANVAS ===  
The `iter_cdc` function reads stream chunks from a binary handle, maintaining a Gear rolling hash state and emits chunks based on specified conditions. It ensures that the emitted chunks meet minimum and average size criteria and aligns with a calculated mask for efficient chunking. The function handles edge cases such as validating input sizes and emitting trailing bytes at the end of the file.
