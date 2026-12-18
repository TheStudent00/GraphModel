---
id: rcg_stage1_packfile.pack_io.support.co_node_scaffold
---
# SUPPORT — Co Node Scaffold

Sub-node `pack_io` (`rcg_stage1_packfile.pack_io`)

## Owned `in_file: true` Symbols (implement ONLY these symbols)

- `write_pack`
- `read_pack`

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
- `ChunkEntry`
- `ManifestEntry`
- `gear_table`
- `mask_for_average`
- `iter_fixed`
- `iter_content_defined`
- `iter_cdc`
- `PackIntegrityError`
- `verify_pack`
- `diff_packs`

## Dependencies & Liaison Brief

- **Dependencies (`DEPS`):** `gear_cdc`
- **Contract Brief:** Handle file I/O operations using the defined chunking and iteration methods.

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

### S13 (section_chars=1515, leaf_chars=1156)

### STORED_LOCAL_UP Factoid Specification Unit

**Purpose:** Ensure strict boundary validation in packfile operations to maintain data integrity.

**Technical Details:**
- **Global Endianness/Magic:** Defined in `GLOBAL_ENDIAN_AND_MAGIC`.
- **Chunk Count:** Defined in `chunk_count`.
- **Chunk Entry Records:** Defined in `ChunkEntry`.
- **Manifest Length:** Defined in `manifest_len`.
- **Manifest Zlib Bytes:** Defined in `manifest_zlib_bytes`.
- **Pack SHA256 Checksum:** Defined in `pack_sha256`.

**Error Handling:**
- **PackIntegrityError:** Raised when any of the following conditions occur:
  - Bad magic
  - Checksum mismatch
  - Corrupt zlib
  - Chunk OID/length mismatch
  - Missing chunk OID
  - Trailing bytes

**Function Signature:**
```python
def write_pack(out_path: Path | str, files_map: Dict[str, bytes], mtime_ns: Optional[int] = None, mode: int = 0o644) -> Dict[str, Any]:
```

**Invariants:**
- Data integrity is maintained through checksums.
- Compression reduces storage space.

**Operational Context:**
- No additional API surface required for operational scenarios like SSD wear, network issues, thermal throttling, or USB-C hubs.

### S14 (section_chars=1311, leaf_chars=837)

[INTSUM] 
=== PROJECTED_FACTOID_LEAVES ===
- Core Requirements: Strict boundary validation, raises `PackIntegrityError`
- Shared Constants/Formats: `GLOBAL_ENDIAN_AND_MAGIC`, chunk count, entries, manifest length, Zlib bytes, SHA-256 checksum
- Public APIs: `write_pack`, `read_pack`, `verify_pack`, `diff_packs`
- Cross-Cutting Invariants: Data integrity maintained through checksums, compression reduces storage space

=== ANSWER_CANVAS ===
In `cas_pack.py`, the `write_pack` function processes files to create a pack file, ensuring data integrity through checksums and compression. It slices each normalized file, deduplicates unique `ChunkEntry` records, compresses the manifest, and writes the pack file with a SHA-256 checksum. The `read_pack` function reads and validates the pack file, raising `PackIntegrityError` on corruption.

### S15 (section_chars=1455, leaf_chars=1041)

### [INTSUM]  
=== PROJECTED_FACTOID_LEAVES ===  
- Core Requirements: Strict boundary validation, raises `PackIntegrityError`
- Shared Constants/Formats: `GLOBAL_ENDIAN_AND_MAGIC`, chunk count, entries, manifest length, Zlib bytes, SHA-256 checksum
- Public APIs: `write_pack`, `read_pack`, `verify_pack`, `diff_packs`
- Cross-Cutting Invariants: Data integrity maintained through checksums, compression reduces storage space

=== ANSWER_CANVAS ===  
The `STORED_LOCAL_UP` section describes the process of writing a pack file using the `cas_pack.py` module. It involves slicing each normalized file in `files_map`, deduplicating unique `ChunkEntry` records by `oid`, encoding `canonical_bytes`, compressing via `manifest_zlib_bytes = zlib.compress(canonical_bytes, level=6)`, building `body`, appending `pack_sha256 = hashlib.sha256(body).digest()`, writing `out_path`, and returning metadata (`manifest_oid`, `chunks`, `files`, `pack_sha256`). This process ensures that the pack file is created with integrity checks and efficient storage.

### S17 (section_chars=1471, leaf_chars=1402)

[INTSUM]  
=== PROJECTED_FACTOID_LEAVES ===  
- Core Requirements: Strict boundary validation, raises `PackIntegrityError`
- Shared Constants/Formats: `GLOBAL_ENDIAN_AND_MAGIC`, chunk count, entries, manifest length, Zlib bytes, SHA-256 checksum
- Public APIs: `write_pack`, `read_pack`, `verify_pack`, `diff_packs`
- Cross-Cutting Invariants: Data integrity maintained through checksums, compression reduces storage space

=== ANSWER_CANVAS ===  
This function performs full structural and cryptographic verification of `pack_path`: checks `GLOBAL_ENDIAN_AND_MAGIC`, verifies the 32-byte `pack_sha256` trailer over all preceding bytes, validates zero extra trailing bytes after `manifest_zlib_bytes`, decodes and verifies every `ChunkEntry` (length + `b"chunk\x00"` SHA-256 OID), decodes the compressed manifest, and confirms every `ManifestEntry` references only existing chunk OIDs whose raw lengths sum to `entry.total_size`. Raises `PackIntegrityError` on any defect. Returns exact dict:
```json
{
  "ok": True,
  "chunks": N,
  "files": M,
  "raw_bytes": R,
  "stored_bytes": S,
  "dedup_ratio": round(R / max(1, S), 3)
}
```
where `N` is unique chunk count, `M` is file count, `R` is total logical `raw_bytes`, and `S` is total stored chunk payload `comp_len` bytes.

Cross-cutting invariants ensure that data integrity is maintained through checksums and that compression reduces storage space.
