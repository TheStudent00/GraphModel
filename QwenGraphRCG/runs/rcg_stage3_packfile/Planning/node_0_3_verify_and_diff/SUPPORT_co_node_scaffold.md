---
id: rcg_stage1_packfile.verify_and_diff.support.co_node_scaffold
---
# SUPPORT — Co Node Scaffold

Sub-node `verify_and_diff` (`rcg_stage1_packfile.verify_and_diff`)

## Owned `in_file: true` Symbols (implement ONLY these symbols)

- `PackIntegrityError`
- `verify_pack`
- `diff_packs`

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
- `write_pack`
- `read_pack`

## Dependencies & Liaison Brief

- **Dependencies (`DEPS`):** `pack_io`
- **Contract Brief:** Verify pack integrity and compute differences between packs.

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

### S8 (section_chars=1726, leaf_chars=2100)

### [INTSUM]  
=== PROJECTED_FACTOID_LEAVES ===  
- Shared Constants/Formats:  
  - SHA-256 for unique identifiers  
  - zlib compression with level 6  
  - Big-endian struct pack: >32sIIB  
  - POSIX permissions for manifest entries  

- Public APIs:  
  - ChunkEntry class/dataclass creation  
  - Compression and decompression functions  
  - ManifestEntry creation and serialization  

- Cross-Cutting Invariants:  
  - Payload size validation  
  - Integrity and checksum checks  
  - Path encoding and validation  

=== ANSWER_CANVAS ===  
The system uses a binary format to serialize records and a structured data class to represent files in snapshots. The binary format includes a header with metadata and a payload, which can be either raw or compressed using ZLIB. The manifest entries are sorted lexicographically by their paths to ensure consistency across different systems.

ManifestEntry dataclass fields: rel_path, mode, mtime_ns, total_size, chunk_oids  
rel_path encoding constraints: no empty strings, leading slashes, Windows backslashes, NUL bytes, ., ..  
ManifestEntry sorting: strict lexicographical by rel_path.encode("utf-8")  

encode_manifest function: big-endian struct packing for entries  
manifest_oid calculation: SHA-256 hash of "manifest\x00" + canonical_bytes  

Binary serialized record layout:  
  - struct.pack(">32sIIB", oid, raw_len, comp_len, flags) + stored_bytes  
  - raw_len == len(raw_bytes)  
  - comp_len == len(stored_bytes)  
  - flags in (FLAG_RAW, FLAG_ZLIB)  

Deserialization contract: unpack the 41-byte header, read `comp_len` bytes of `stored_bytes` (raising `PackIntegrityError` on premature EOF or unknown `flags` not in `{0x00, 0x01}`). If `flags == FLAG_ZLIB`, call `zlib.decompress(stored_bytes)` inside `try/except zlib.error` raising `PackIntegrityError`. Verify `len(raw_bytes) == raw_len` and `hashlib.sha256(b"chunk\x00" + raw_bytes).digest() == oid`, else raise `PackIntegrityError`. Both `raw_len` and `comp_len` MUST fit unsigned 32-bit big-endian integers cleanly, with zero padding bytes between the 41-byte header and payload.

### S11 (section_chars=1367, leaf_chars=691)

### STORED_LOCAL_UP Factoid Specification Unit

**Manifest OID Calculation:**
```python
manifest_oid = hashlib.sha256(b"manifest\x00" + canonical_bytes).hexdigest()
```
This line calculates the manifest OID using a SHA-256 hash of the byte string `"manifest\x00"` concatenated with the canonical bytes of the manifest.

**Integer Counters and Sizes:**
All integer counters and sizes use unsigned big-endian `>Q` framing to ensure determinism across different CPU architectures and platforms.

**Error Handling:**
If any corrupt frame, truncated header, or unexpected trailing bytes are detected after the 32-byte footer checksum, a `PackIntegrityError` is raised to indicate data corruption.

### S12 (section_chars=1817, leaf_chars=818)

### STORED_LOCAL_UP Factoid Specification Unit

**Technical Requirements:**
- **Global Endian and Magic:** 8 bytes
- **Chunk Count:** Unsigned integer greater than 4 bytes
- **Chunk Entry Records:** Each record includes path length, path bytes, mode, mtime_ns, total size, and chunk count.
- **Manifest Length:** Unsigned long greater than 8 bytes
- **Manifest Zlib Bytes:** Compressed bytes using zlib algorithm.
- **Pack SHA-256 Checksum:** 32 bytes over all preceding bytes.

**Invariants:**
- Any corrupt frame, truncated header, or unexpected trailing bytes left over after the 32-byte footer checksum MUST raise `PackIntegrityError(ValueError)`.

**Error Handling:**
- Raise `PackIntegrityError` if any corrupt frame, truncated header, or unexpected trailing bytes are detected after the 32-byte footer checksum.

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
