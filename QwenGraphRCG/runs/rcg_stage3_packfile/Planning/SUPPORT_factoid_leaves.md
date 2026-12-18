---
id: rcg_stage1_packfile.support.factoid_leaves
---
# SUPPORT — Factoid Leaves

- `slice_count`: 18
- `overlap_ratio`: 0.5
- `local_depth`: 2
- `global_depth`: 4

## Overview & Apex

APEX: ```plaintext
[INTSUM] 
=== PROJECTED_FACTOID_LEAVES ===
- System-Wide Requirements:
  - Reject complex algorithms
  - Use Gear rolling hash
  - Ensure data integrity

=== ANSWER_CANVAS ===
- Shared Constants/Formats:
  - SHA-256
  - zlib level 6
  - Big-endian struct pack

- Public APIs:
  - Create ChunkEntry
  - Compress/Decompress data
  - Manage manifest entries

- Cross-Cutting Invariants:
  - Payload size validation
  - Integrity checks
  - Path validation
```
TOP_BRANCHES: **System-Wide Requirements:**
- Reject complex algorithms
- Use Gear rolling hash
- Ensure data integrity

**Shared Constants/Formats:**
- SHA-256
- zlib level 6
- Big-endian struct pack

**Public APIs:**
- Create ChunkEntry
- Compress/Decompress data
- Manage manifest entries

**Cross-Cutting Invariants:**
- Payload size validation
- Integrity checks
- Path validation | **LEFT:**  
- Binary serialization: struct.pack(">32sIIB", oid, raw_len, comp_len, flags) + stored_bytes  
- ManifestEntry fields: rel_path, mode, mtime_ns, total_size, chunk_oids  
- Sorting: strict lexicographical by rel_path.encode("utf-8")  
- Encoding constraints: no empty strings, leading/trailing slashes, Windows backslashes, NUL bytes, ., ..  
- Compression: FLAG_RAW, FLAG_ZLIB  
- OID calculation: SHA-256 hash of "manifest\x00" + canonical_bytes  
- API: encode_manifest function  
- Format: Big-endian struct packing  
- Integrity check post-32-byte footer checksum  

**RIGHT:**  
- Core Requirements: Strict boundary validation, raises `PackIntegrityError`  
- Shared Constants/Formats: `GLOBAL_ENDIAN_AND_MAGIC`, chunk count, entries, manifest length, Zlib bytes, SHA-256 checksum  
- Public APIs: `write_pack`, `read_pack`, `verify_pack`, `diff_packs`  
- Cross-Cutting Invariants: Data integrity maintained through checksums, compression reduces storage space

## Infused Leaves (`L_down_0`, `S0..S17`)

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

### S3 (section_chars=1797, leaf_chars=349)

[INTSUM] 
=== PROJECTED_FACTOID_LEAVES ===
- GLOBAL_ENDIAN_AND_MAGIC = b"CASPK\x00\x01\x00"
- GEAR_SEED = 0x9E3779B97F4A7C15
- MIN_CHUNK = 4096
- AVG_CHUNK = 16384
- MAX_CHUNK = 65536
- READ_BLOCK = 1 << 20
- MASK64 = 0xFFFFFFFFFFFFFFFF

=== ANSWER_CANVAS ===
Historical anecdotes and rejected whiteboard proposals not included in this factoid leaf.

### S4 (section_chars=1834, leaf_chars=673)

### [INTSUM]  
=== PROJECTED_FACTOID_LEAVES ===  
- Constants: `GEAR_SEED`, `MIN_CHUNK`, `AVG_CHUNK`, `MAX_CHUNK`, `READ_BLOCK`, `MASK64`
- Function: `iter_cdc(handle, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK)`

=== ANSWER_CANVAS ===  
The `iter_cdc` function reads stream chunks from a binary handle, maintaining a Gear rolling hash state and emits chunks based on specified conditions. It ensures that the emitted chunks meet minimum and average size criteria and aligns with a calculated mask for efficient chunking. The function handles edge cases such as validating input sizes and emitting trailing bytes at the end of the file.

### S5 (section_chars=1828, leaf_chars=1000)

### ULTRA-DENSE Super-Local Chunk Entry Records & Zlib Frame Format

#### Constants
- `SHA_256_DIGEST_SIZE`: 32 bytes
- `ZLIB_COMPRESSION_LEVEL`: 6
- `BIG_ENDIAN_STRUCT_PACK`: ">32sIIB"

#### Structs
- `ChunkEntry`:
  - `oid`: 32-byte SHA-256 digest
  - `raw_len`: Length of uncompressed data
  - `comp_len`: Length of compressed data
  - `flags`: Compression flag (`FLAG_RAW` or `FLAG_ZLIB`)
  - `payload`: Compressed or uncompressed data

#### Invariants
- Compression occurs if the compressed size is smaller than the uncompressed size plus 8 bytes.
- The system uses zlib for compression, adhering to POSIX permissions for manifest entries.
- Payloads and paths are validated across all operations.

#### Historical Background
The original design team debated alternative algorithms but ultimately settled on Gear rolling hash and binary manifest framing due to performance and simplicity. Rabin fingerprints, Buzhash, and XML manifests were rejected due to their inefficiencies and complexities.

### S6 (section_chars=1728, leaf_chars=1438)

### STORED_LOCAL_UP Factoid Specification Unit

**Constants/Formats**:
- SHA-256 for unique identifiers
- zlib compression with level 6
- Big-endian struct pack: >32sIIB
- POSIX permissions for manifest entries

**ChunkEntry Record**:
- `oid`: 32-byte SHA-256 digest.
- `raw_len`: Length of uncompressed data.
- `comp_len`: Length of compressed data.
- `flags`: Compression flag (`FLAG_RAW` or `FLAG_ZLIB`).
- `payload`: Compressed or uncompressed data.

**Compression Logic**:
- Use `zlib.compress` with level 6.
- Store compressed if `comp_len + 8 <= raw_len`, else store raw.

**Serialization**:
- Big-endian struct pack: >32sIIB
- Variable-length payload follows header.

**Deserialization**:
- Unpack header, read payload.
- Decompress if necessary.
- Validate integrity and checksum.

**Invariants**:
- Payload size validation.
- Integrity and checksum checks.
- Path encoding and validation.

**ChunkEntry Class**:
- `oid: bytes` (32-byte SHA-256)
- `raw_len: uint32`
- `comp_len: uint32`
- `flags: uint8 (0x00 or 0x01)`
- `payload: bytes`

**Domain Separation Prefix**:
- `b"chunk\x00"` prevents cross-type hash collisions with manifests.

**Compression Threshold Rule**:
- Compute `comp = zlib.compress(raw_bytes, level=6)`.
- Store `FLAG_ZLIB` with `stored_bytes = comp` and `comp_len = len(comp)` if `len(comp) + 8 <= len(raw_bytes);` otherwise, store `FLAG_RAW` with `stored_bytes = raw_bytes` and `comp_len = len(raw_bytes)`.

### S7 (section_chars=1733, leaf_chars=2655)

### CHUNKENTRY DATACLASS AND SERIALIZATION F ACTOID LEAF

**Constants/Formats:**
- SHA-256 for unique identifiers
- zlib compression with level 6
- Big-endian struct pack: >32sIIB
- POSIX permissions for manifest entries

**ChunkEntry Class/Dataclass Creation:**
- `oid`: bytes (32-byte SHA-256)
- `raw_len`: uint32
- `comp_len`: uint32
- `flags`: uint8 (0x00 or 0x01)
- `payload`: bytes

**Compression Logic:**
- Use `zlib.compress` with level 6
- Store compressed if `comp_len + 8 <= raw_len`, else store raw

**Serialization:**
- Big-endian struct pack: >32sIIB
- Variable-length payload follows header

**Deserialization:**
- Unpack header, read payload
- Decompress if necessary
- Validate integrity and checksum

**Binary Serialized Record Layout:**
- `struct.pack(">32sIIB", oid, raw_len, comp_len, flags) + stored_bytes`
- `raw_len == len(raw_bytes)`
- `comp_len == len(stored_bytes)`
- `flags in (FLAG_RAW, FLAG_ZLIB)`

**Example Usage:**
```python
import hashlib
import zlib
from dataclasses import dataclass, field
from typing import Tuple

# Constants
FLAG_RAW = 0x00
FLAG_ZLIB = 0x01

# Dataclass definition
@dataclass(frozen=True)
class ChunkEntry:
    oid: bytes
    raw_len: int
    comp_len: int
    flags: int
    payload: bytes

def create_chunk_entry(data: bytes) -> ChunkEntry:
    oid = hashlib.sha256(b"chunk\x00" + data).digest()
    comp_data = zlib.compress(data, level=6)
    comp_len = len(comp_data)
    raw_len = len(data)
    flags = FLAG_ZLIB if comp_len + 8 <= raw_len else FLAG_RAW
    payload = comp_data if flags == FLAG_ZLIB else data
    return ChunkEntry(oid, raw_len, comp_len, flags, payload)

def serialize_chunk_entry(chunk: ChunkEntry) -> bytes:
    return struct.pack(">32sIIB", chunk.oid, chunk.raw_len, chunk.comp_len, chunk.flags) + chunk.payload

def deserialize_chunk_entry(data: bytes) -> ChunkEntry:
    header = data[:41]
    stored_bytes = data[41:]
    oid, raw_len, comp_len, flags = struct.unpack(">32sIIB", header)
    if flags == FLAG_ZLIB:
        try:
            payload = zlib.decompress(stored_bytes)
        except zlib.error:
            raise ValueError("Invalid zlib compressed data")
    elif flags == FLAG_RAW:
        payload = stored_bytes
    else:
        raise ValueError("Unknown flags value")

    if len(payload) != raw_len or hashlib.sha256(b"chunk\x00" + payload).digest() != oid:
        raise ValueError("Data integrity check failed")

    return ChunkEntry(oid, raw_len, comp_len, flags, payload)
```

This leaf provides a detailed specification for creating, serializing, and deserializing `ChunkEntry` objects, ensuring data integrity and proper handling of compression.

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

### S9 (section_chars=1425, leaf_chars=1539)

### Medium-Density Snapshot Index & Canonical Manifest Tree

**ManifestEntry Data Class:**
```python
from dataclasses import dataclass, frozen
import time

@dataclass(frozen=True)
class ManifestEntry:
    rel_path: str
    mode: int = 0o644
    mtime_ns: int = time.time_ns()
    total_size: int = 0
    chunk_oids: tuple[bytes, ...] = ()
```

**Path Validation:**
- Empty strings, leading `/`, Windows backslashes `\`, NUL bytes `\x00`, `.` or `..` traversal components, and duplicate `rel_path` entries raise `ValueError`.

**Canonical Ordering:**
All `ManifestEntry` items must be sorted strictly lexicographically by `rel_path.encode("utf-8")` before serialization.

**Canonical Binary Manifest Bytes:**
```python
def encode_manifest(entries: list[ManifestEntry]) -> bytes:
    canonical_bytes = bytearray()
    canonical_bytes.extend(struct.pack(">Q", len(entries)))
    for entry in entries:
        path_b = entry.rel_path.encode("utf-8")
        canonical_bytes.extend(struct.pack(">Q", len(path_b)) + path_b)
        canonical_bytes.extend(struct.pack(">IQQQ", entry.mode, entry.mtime_ns, entry.total_size, len(entry.chunk_oids)))
        canonical_bytes.extend(b"".join(entry.chunk_oids))
    return canonical_bytes
```

**Manifest OID Calculation:**
```python
import hashlib

def manifest_oid(canonical_bytes: bytes) -> bytes:
    return hashlib.sha256(b"manifest\x00" + canonical_bytes).digest()
```

**Endianness:**
Big-endian (`>`) is used for struct packing.

**Error Handling:**
- Path validation errors raise `ValueError`.

### S10 (section_chars=1049, leaf_chars=940)

### STORED_LOCAL_UP

**Factoid Specification Unit**

All `ManifestEntry` items MUST be sorted strictly lexicographically by `rel_path.encode("utf-8")` before serialization to ensure identical directory trees yield bit-for-bit identical manifests regardless of filesystem traversal order.

Canonical binary manifest bytes (`encode_manifest(entries)`):
- Big-endian framing: `struct.pack(">Q", len(entries))`
- For each entry:
  - `path_b = entry.rel_path.encode("utf-8")`
  - `struct.pack(">Q", len(path_b)) + path_b`
  - `struct.pack(">IQQQ", entry.mode, entry.mtime_ns, entry.total_size, len(entry.chunk_oids))`
  - `b"".join(entry.chunk_oids)`
- `manifest_oid = hashlib.sha256(b"manifest\x00" + canonical_bytes).hexdigest()` (64-char lowercase hex string stored in returned snapshot metadata).

All integer counters and sizes use unsigned big-endian `>Q` framing to maintain strict determinism across host CPU architectures and platforms.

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

### S16 (section_chars=1639, leaf_chars=681)

### STORED_LOCAL_UP Factoid Specification Unit

**Technical Requirements:**
- Validates `len(data) >= 52`
- Checks `data[:8] == GLOBAL_ENDIAN_AND_MAGIC`
- Verifies `hashlib.sha256(data[:-32]).digest() == data[-32:]`

**Constants and Formats:**
- `GLOBAL_ENDIAN_AND_MAGIC` (shared constant)
- `PackIntegrityError` (error class)

**Function Implementation:**
```python
def verify_pack(pack_path: Path | str) -> Dict[str, Any]:
    # Function implementation here
```

**Invariants:**
- Ensures data integrity through checksums
- Maintains compression efficiency

**Returns:**
- Dictionary containing verification results (`chunks`, `files`, `raw_bytes`, `stored_bytes`, `dedup_ratio`)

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
