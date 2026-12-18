---
id: gst_revlog_rcg.support.factoid_leaves
---
# SUPPORT — Factoid Leaves

- `slice_count`: 19
- `overlap_ratio`: 0.5
- `local_depth`: 2
- `global_depth`: 5

## Overview & Apex

APEX: **System-Wide Requirements:**
- Ensure data integrity through checksums and validation.
- Implement robust error handling for invalid inputs and states.
- Data integrity via SHA-256 hashes.
- Consistent binary formats for index entries and revlog files.

**Shared Constants/Formats:**
- `NULL_REV`: Constant representing a null revision ID (`b"\x00" * 32`).

**Public APIs:**
- `checkout_revision`: Validates, walks back, decompresses, and returns raw bytes.
- `branch_diff_lines`: Computes differences between two revisions in a revlog.

**Cross-Cutting Invariants:**
- Opcode Validation: Ensure only known opcodes (0 and 1) are used in delta operations.
- Length Assertions: Validate lengths of input and output buffers to prevent buffer overflows and underflows.
- Record kinds (`SNAPSHOT`, `DELTA`) must be correctly handled.
- Base revisions must reference valid records.
- Payload lengths and node OIDs must match computed values.
- Index entry structure fixed binary format.
- Footer verification appends SHA-256 hash.
- Checkout and base revision resolution during verification.
TOP_BRANCHES: **System-Wide Requirements:**
- Ensure data integrity through checksums and validation.
- Implement robust error handling for invalid inputs and states.
- Data integrity via SHA-256 hashes.
- Consistent binary formats for index entries and revlog files.

**Shared Constants/Formats:**
- `NULL_REV`: Constant representing a null revision ID (`b"\x00" * 32`).
- `DeltaHeaderFormat`: Format string for encoding delta headers (`struct.pack(">QQI", base_len, target_len, op_count)`).
- `KIND_SNAPSHOT`, `KIND_DELTA`.

**Public APIs:**
- `apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes`: Applies a delta to a base byte sequence to reconstruct the target.
- `encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes`: Encodes a delta from a base to a target byte sequence.
- `checkout_revision`: Validates, walks back, decompresses, and returns raw bytes.
- `build_delta_chain`: Builds a delta chain from a revision ID.
- `verify_record`: Verifies individual record integrity.
- `write_revlog`: Writes records to a revlog file.
- `read_revlog`: Reads records from a revlog file.
- `verify_revlog`: Verifies the integrity of a revlog file.

**Cross-Cutting Invariants:**
- Opcode Validation: Ensure only known opcodes (0 and 1) are used in delta operations.
- Length Assertions: Validate lengths of input and output buffers to prevent buffer overflows and underflows.
- Record kinds (`SNAPSHOT`, `DELTA`) must be correctly handled.
- Base revisions must reference valid records.
- Payload lengths and node OIDs must match computed values.
- Index entry structure fixed binary format.
- Footer verification appends SHA-256 hash.
- Checkout and base revision resolution during verification. | ```python
# LEFT
def write_output(records, out_path):
    body = b''.join(rec.payload for rec in records)
    footer_sha256 = hashlib.sha256(body).digest()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(body + footer_sha256)
    return {
        "revisions": len(records),
        "snapshots": sum(1 for rec in records if rec.kind == KIND_SNAPSHOT),
        "deltas": sum(1 for rec in records if rec.kind == KIND_DELTA),
        "head_oid": records[-1].node_oid.hex() if records else "00" * 32,
        "revlog_sha256": footer_sha256.hex(),
    }

# RIGHT
def branch_diff_lines(records: List[RevRecord], rev_a: int, rev_b: int) -> Dict[str, Any]:
    """Compute differences between two revisions in a revlog."""
    bytes_a = checkout_revision(records, rev_a)
    bytes_b = checkout_revision(records, rev_b)
    lines_a = bytes_a.decode("utf-8", errors="replace").splitlines()
    lines_b = bytes_b.decode("utf-8", errors="replace").splitlines()
    added_lines = 0
    removed_lines = 0
    for opcode in difflib.SequenceMatcher(None, lines_a, lines_b, autojunk=False).get_opcodes():
        if opcode[0] == 'insert':
            added_lines += (opcode[4] - opcode[3])
        elif opcode[0] == 'delete':
            removed_lines += (opcode[2] - opcode[1])
        elif opcode[0] == 'replace':
            added_lines += (opcode[4] - opcode[3])
            removed_lines += (opcode[2] - opcode[1])
    unified_diff = list(difflib.unified_diff(lines_a, lines_b, fromfile=f"rev:{rev_a}", tofile=f"rev:{rev_b}", lineterm=""))
    return {
        "rev_a": rev_a,
        "rev_b": rev_b,
        "oid_a": records[rev_a].node_oid.hex(),
        "oid_b": records[rev_b].node_oid.hex(),
        "added_lines": added_lines,
        "removed_lines": removed_lines,
        "unified_diff": unified_diff
    }
```

## Infused Leaves (`L_down_0`, `S0..S18`)

### S0 (section_chars=1737, leaf_chars=1736)

# GitSpaceTime Binary Revlog & Line-Block Delta-Chain Snapshot Store (`gst_revlog.py`)

## 1. Purpose, Scope, and Pure-Stdlib Mandate

`gst_revlog.py` implements an immutable, single-file binary revision log (`revlog`) and line-block delta-chain snapshot store for `GitSpaceTime`. Every revision stores either a full `zlib`-compressed base snapshot or a `zlib`-compressed binary delta patch anchored to its `parent_rev` (`base_rev`), bounded by a hard delta-chain depth cap (`MAX_DELTA_CHAIN = 4`) and protected end-to-end by per-record SHA-256 payload digests, Merkle-chained parent-ordered `node_oid` hashes, and a whole-file SHA-256 integrity trailer.

Implementation MUST use **pure Python standard library only**:
`dataclasses`, `difflib`, `hashlib`, `pathlib`, `struct`, `typing`, `zlib` (plus `__future__.annotations`).
No third-party packages (`numpy`, `zstandard`, `lz4`, `msgpack`, `pydantic`, etc.) and no external subprocess calls are permitted.

### Exact Public Export Contract (18 Required Symbols)

1. `REVLOG_MAGIC = b"GSTRVL\x01\x00"`
2. `KIND_SNAPSHOT = 0`
3. `KIND_DELTA = 1`
4. `NULL_REV = -1`
5. `MAX_DELTA_CHAIN = 4`
6. `INDEX_ENTRY_STRUCT = ">iiiiII32s32s"`
7. `class RevlogIntegrityError(ValueError): pass`
8. `@dataclass(frozen=True) class DeltaOp` (`op: int`, `offset: int`, `length: int`, `literal: bytes`)
9. `@dataclass(frozen=True) class RevRecord` (`rev_id: int`, `parent_rev: int`, `second_parent_rev: int`, `base_rev: int`, `kind: int`, `raw_len: int`, `payload_len: int`, `node_oid: bytes`, `payload: bytes`)
10. `compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b"\x00" * 32, second_parent_oid: bytes = b"\x00" * 32) -> bytes`
11. `encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes`

### S1 (section_chars=1780, leaf_chars=130)

No third-party packages (`numpy`, `zstandard`, `lz4`, `msgpack`, `pydantic`, etc.) and no external subprocess calls are permitted.

### S2 (section_chars=1469, leaf_chars=700)

### Function: `apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes`

Applies a delta-encoded revision to a base revision.

#### Parameters:
- `base_bytes`: The original base revision as bytes.
- `delta_bytes`: The delta-encoded changes as bytes.

#### Returns:
- The resulting revision after applying the delta as bytes.

#### Implementation Notes:
- This function decodes the delta operations and applies them to the base bytes to produce the final revision.
- It uses the `DeltaOp` data class to parse the delta operations.
- The `apply_delta` function ensures that the delta operations are correctly applied to the base bytes, handling insertions, deletions, and substitutions efficiently.

### S3 (section_chars=1462, leaf_chars=1009)

### STORED_LOCAL_UP Factoid Specification

**REJECTED Storage Methods:**
- **SQLite WAL Blob Store (`gst_sqlite_v0`):** Rejected due to multi-file sidecars breaking atomic single-file snapshot shipping and adding `sqlite3` lock contention.
- **BSON + LZMA Envelope (`gst_bson_lzma`):** Rejected due to 18x slower random-access checkout on small text revisions and requiring third-party `bson` codecs.
- **Sorted-Parent Symmetric Merge IDs (`gst_symmerge`):** Rejected as sorting `[parent_oid, second_parent_oid]` lexicographically hid merge direction.

**Global Context:**
- `REVLOG_MAGIC = b"GSTRVL\x01\x00"` — 8-byte ASCII+version magic prefix (`GSTRVL`, major `1`, minor `0`).
- `KIND_SNAPSHOT = 0` — `uint8`/`uint32` record kind indicating `payload` is `zlib.compress(raw_bytes, 6)` of the full revision content (`base_rev == rev_id`).
- `KIND_DELTA = 1` — `uint8`/`uint32` record kind indicating `payload` is `zlib.compress(encode_delta(parent_bytes, raw_bytes), 6)` anchored to `base_rev == parent_rev`.

### S4 (section_chars=1768, leaf_chars=356)

### Sorted-Parent Symmetric Merge IDs (`gst_symmerge` — REJECTED)

Sorting `[parent_oid, second_parent_oid]` lexicographically before hashing hid which branch was merged *into* which (`first-parent` vs `second-parent` asymmetry). That idea was abandoned permanently: `compute_node_oid` MUST hash `(parent_oid, second_parent_oid)` in exact positional order!

### S5 (section_chars=1734, leaf_chars=2278)

**Constants:**
- `NULL_REV = -1` — signed `int32` sentinel used when `parent_rev` or `second_parent_rev` has no parent.
- `MAX_DELTA_CHAIN = 4` — maximum consecutive `KIND_DELTA` hops allowed above the nearest `KIND_SNAPSHOT` ancestor.

**Structures:**
- `INDEX_ENTRY_STRUCT = ">iiiiII32s32s"` — 88-byte big-endian fixed index record with fields in exact order:
  `(rev_id: int32, parent_rev: int32, second_parent_rev: int32, base_rev: int32, kind: uint32, payload_len: uint32, node_oid: 32s, payload_sha256: 32s)`.
  Notice `struct.calcsize(">iiiiII32s32s") == 88`.

**Exceptions:**
- `class RevlogIntegrityError(ValueError): pass` — raised on every structural, bounds, cycle, magic, truncation, trailing-byte, `zlib`, `payload_sha256`, `node_oid`, or delta-opcode integrity failure.

**Data Classes:**
- `@dataclass(frozen=True) class DeltaOp`:
  - `op: int` (`0` for `COPY`, `1` for `INSERT`)
  - `offset: int` (byte offset in `base_bytes` for `COPY`; `0` for `INSERT`)
  - `length: int` (byte length copied for `COPY`; `len(literal)` for `INSERT`)
  - `literal: bytes` (`b""` for `COPY`; inserted byte slice for `INSERT`)
- `@dataclass(frozen=True) class RevRecord`:
  - `rev_id: int`
  - `parent_rev: int`
  - `second_parent_rev: int`
  - `base_rev: int`
  - `kind: int`
  - `raw_len: int`
  - `payload_len: int`
  - `node_oid: bytes` (32-byte SHA-256 revision object ID)
  - `payload: bytes` (`zlib`-compressed snapshot or delta bytes)

**Functions:**

- **`compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b"\x00" * 32, second_parent_oid: bytes = b"\x00" * 32) -> bytes`**
  - Computes the 32-byte raw SHA-256 digest:
    ```python
    import hashlib
    def compute_node_oid(raw_bytes: bytes, parent_oid: bytes = b"\x00" * 32, second_parent_oid: bytes = b"\x00" * 32) -> bytes:
        return hashlib.sha256(b"gst-node\x00" + parent_oid + second_parent_oid + raw_bytes).digest()
    ```

- **`encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes`**
  - Encodes a binary delta from `base_bytes` to `target_bytes` using `difflib.SequenceMatcher` and returns serialized delta operations.

- **`apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes`**
  - Applies a binary delta encoded by `encode_delta` to `base_bytes` and returns the resulting bytes.

### S6 (section_chars=1725, leaf_chars=1073)

**Factoid Specification Unit:**

The `STORED_LOCAL_UP` structure represents a serialized binary format for storing local updates in a version control system. It consists of two fields:

- `length: int` (byte length copied for `COPY`; `len(literal)` for `INSERT`)
- `literal: bytes` (`b""` for `COPY`; inserted byte slice for `INSERT`)

This structure is used within the `RevRecord` data class, which encapsulates information about a revision in the repository. The `RevRecord` includes details such as revision IDs, parent revisions, base revision, kind of content, lengths of raw and payload data, a 32-byte SHA-256 revision object ID (`node_oid`), and the actual payload data (`snapshot` or `delta`).

For more detailed operations like computing the node OID, encoding deltas, and applying deltas, refer to the provided code snippets in the `ABOVE_LEFT:` and `ABOVE_RIGHT:` sections. These snippets include implementations of `compute_node_oid`, `encode_delta`, and `apply_delta`, which are essential for managing the integrity and consistency of revisions in the system.

### S7 (section_chars=1775, leaf_chars=1105)

### `encode_delta(base_bytes: bytes, target_bytes: bytes) -> bytes`
- Decomposes `target_bytes` into a sequence of `DeltaOp` instructions using `difflib.SequenceMatcher`.
- Emits `DeltaOp(op=1, offset=0, length=b_idx - t_pos, literal=target_bytes[t_pos:b_idx])` for insertions.
- Emits `DeltaOp(op=0, offset=a_idx, length=size, literal=b"")` for copies.
- Serializes the delta stream in big-endian binary:
  - Header: `struct.pack(">QQI", len(base_bytes), len(target_bytes), len(ops))`.
  - Each op follows:
    - `b"\x00" + struct.pack(">II", op.offset, op.length)` for COPY operations.
    - `b"\x01" + struct.pack(">I", len(op.literal)) + op.literal` for INSERT operations.

### `apply_delta(base_bytes: bytes, delta_bytes: bytes) -> bytes`
- Validates `len(delta_bytes) >= 20`, raising `RevlogIntegrityError` otherwise.
- Unpacks `expected_base_len, expected_target_len, op_count` from the header.
- Verifies `len(base_bytes) == expected_base_len`, raising `RevlogIntegrityError` if not.
- Iterates over each op, ensuring `pos < len(delta_bytes)` before reading the opcode and applying it accordingly.

### S8 (section_chars=1801, leaf_chars=1674)

**Factoid Specification Unit:**

**Purpose:** Define the binary format for storing a delta between two revisions.

**Technical Details:**
- **Header Format:** The first 20 bytes represent the header, structured as follows:
  - `base_len`: A 64-bit unsigned integer indicating the length of the base revision.
  - `target_len`: A 64-bit unsigned integer indicating the length of the target revision.
  - `op_count`: A 32-bit unsigned integer indicating the number of operations in the delta.

- **Operations:**
  - Each operation is encoded as follows:
    - If the operation is a `COPY` (opcode 0), it consists of:
      - An 8-byte structure: `b"\x00" + struct.pack(">II", op.offset, op.length)`
      - Where `op.offset` is a 32-bit unsigned integer indicating the offset in the base revision where the copy starts.
      - And `op.length` is a 32-bit unsigned integer indicating the length of the segment to copy.
    - If the operation is an `INSERT` (opcode 1), it consists of:
      - An 8-byte structure: `b"\x01" + struct.pack(">I", len(op.literal))`
      - Followed by the literal bytes to insert.

**Invariants:**
- The total length of the delta must match the sum of the lengths of the base and target revisions.
- All offsets and lengths within operations must be valid according to the base revision's length.

**Error Handling:**
- Raise `RevlogIntegrityError` if the delta length is less than 20 bytes.
- Raise `RevlogIntegrityError` if the base length does not match the expected length.
- Raise `RevlogIntegrityError` if any operation exceeds the bounds of the base revision.
- Raise `RevlogIntegrityError` if there are extra bytes at the end of the delta.

### S9 (section_chars=1756, leaf_chars=853)

**Factoid Specification Unit:**

If `opcode == 0` (`COPY`), ensure `pos + 8 <= len(delta_bytes)`, unpack `offset, length = struct.unpack_from(">II", delta_bytes, pos)`, `pos += 8`. Validate `offset + length <= len(base_bytes)`, else raise `RevlogIntegrityError`. Append `base_bytes[offset : offset + length]`.

Else if `opcode == 1` (`INSERT`), ensure `pos + 4 <= len(delta_bytes)`, unpack `(lit_len,) = struct.unpack_from(">I", delta_bytes, pos)`, `pos += 4`. Validate `pos + lit_len <= len(delta_bytes)`, else raise `RevlogIntegrityError`. Append `delta_bytes[pos : pos + lit_len]`, `pos += lit_len`.

Else, raise `RevlogIntegrityError` (unknown opcode).

After executing `op_count` ops, verify `pos == len(delta_bytes)` (zero trailing bytes) AND `len(out) == expected_target_len`, else raise `RevlogIntegrityError`.

Return the reconstructed `bytes`.

### S10 (section_chars=1691, leaf_chars=865)

**Factoid Specification Unit**

The `STORED_LOCAL_UP` section specifies that all implementations MUST adhere to the following constraints:

- **Magic Header**: The revision log uses the magic header `b"GSTRVL\x01\x00"`.
- **Revision Types**: There are two kinds of revisions: snapshots (`KIND_SNAPSHOT = 0`) and deltas (`KIND_DELTA = 1`).
- **Index Entry Structure**: The index entry structure is fixed at 88 bytes.
- **Footer**: The footer is a 32-byte SHA-256 hash.
- **Variable-Length Varint Encoding**: Variable-length varints must include explicit `expected_base_len` and `expected_target_len` framing to prevent issues with bit-flip fuzzing.
- **XOR-Masked Delta Encoding**: An abandoned proposal for XOR-masked variable-length varint delta encoding (`KIND_XOR = 2`, magic `GSTRVL\x00\x09`, CRC32C footers) was rejected due to failure during bit-flip fuzzing.

### S11 (section_chars=1697, leaf_chars=1953)

**Factoid Specification Unit:**

**Purpose:** To specify the logic for appending a revision to a list of revisions (`append_revision`) and checking out a revision (`checkout_revision`).

**Dependencies:**
- Constants: `REVLOG_MAGIC`, `KIND_SNAPSHOT`, `KIND_DELTA`, `NULL_REV`
- Error Class: `RevlogIntegrityError`
- Helper Functions: `validate_parent`, `validate_second_parent`, `validate_index`, `compute_node_oid`, `is_snapshot`, `is_delta`

**Function: `append_revision(records: List[RevRecord], raw_bytes: bytes, parent_rev: int = NULL_REV, second_parent_rev: int = NULL_REV) -> RevRecord`**

**Logic:**
1. **Validation:**
   - Ensure `second_parent_rev` is either `NULL_REV` or within valid bounds (`0 <= second_parent_rev < len(records)`).
   
2. **OID Calculation:**
   - Compute `parent_oid` based on `parent_rev`.
   - Compute `second_parent_oid` based on `second_parent_rev`.

3. **Node OID Computation:**
   - Calculate `node_oid` using `compute_node_oid`.

4. **Compression:**
   - Compress `raw_bytes` to `snap_zlib`.

5. **Delta Eligibility Determination:**
   - If `parent_rev` is not `NULL_REV`, determine if appending a delta is eligible by walking up the ancestor chain to count delta hops and comparing compressed sizes.

6. **Revision Record Construction:**
   - Create a new `RevRecord` with appropriate fields and append it to `records`.

7. **Return Value:**
   - Return the newly created `RevRecord`.

**Function: `checkout_revision(records: List[RevRecord], rev_id: int) -> bytes`**

**Logic:**
1. **Validation:**
   - Ensure `rev_id` is within valid bounds (`0 <= rev_id < len(records)`).

2. **Checkout Process:**
   - Traverse the revision chain starting from `rev_id` until reaching a `KIND_SNAPSHOT`.
   - Handle both `KIND_SNAPSHOT` and `KIND_DELTA` records appropriately.

3. **Decompression:**
   - Decompress the payload of the final `KIND_SNAPSHOT` record.

4. **Return Value:**
   - Return the decompressed raw bytes.

### S12 (section_chars=1704, leaf_chars=769)

### `append_revision(records: List[RevRecord], raw_bytes: bytes, parent_rev: int = NULL_REV, second_parent_rev: int = NULL_REV) -> RevRecord`
- Validates `0 <= rev_id < len(records)`, otherwise raises `RevlogIntegrityError`.
- Constructs a delta chain `[delta_1, ..., delta_k]` from `rev_id` to a `KIND_SNAPSHOT` record `snap_rec` by walking backwards along `base_rev`.
- Computes `delta_zlib = zlib.compress(encode_delta(parent_bytes, raw_bytes), 6)`.
- Chooses `KIND_DELTA` (`base_rev = parent_rev`, `payload = delta_zlib`) if `parent_rev != NULL_REV` and `len(delta_zlib) < len(snap_zlib)`.
- Otherwise, stores `KIND_SNAPSHOT` with `base_rev = rev_id` and `payload = snap_zlib`.
- Returns a new `RevRecord` containing the computed values and appends it to `records`.

### S13 (section_chars=1785, leaf_chars=1897)

**Factoid Specification Unit:**

To walk backwards along `base_rev` from `rev_id` to build the delta chain `[delta_1, ..., delta_k]` ending at a `KIND_SNAPSHOT` record `snap_rec`:

1. Initialize an empty set `visited` and an empty list `chain`.
2. Set `cur_id` to `rev_id`.
3. While `cur_id` is within bounds (`0 <= cur_id < len(records)`) and not already in `visited`:
   - Add `cur_id` to `visited`.
   - Retrieve the current record `cur` using `records[cur_id]`.
   - Validate `cur`:
     - If `cur.kind == KIND_SNAPSHOT`, ensure `cur.base_rev == cur.rev_id`. If not, raise `RevlogIntegrityError`.
     - If `cur.kind == KIND_DELTA`, ensure `cur.base_rev != cur.rev_id` and `0 <= cur.base_rev < len(records)`. If not, raise `RevlogIntegrityError`.
     - If `cur.kind` is neither `KIND_SNAPSHOT` nor `KIND_DELTA`, raise `RevlogIntegrityError`.
   - If `cur.kind == KIND_SNAPSHOT`, break the loop.
   - If `cur.kind == KIND_DELTA`, append `cur` to `chain` and update `cur_id` to `cur.base_rev`.
4. Decompress `snap_rec.payload` using `zlib.decompress(...)`, raising `RevlogIntegrityError` if decompression fails.
5. Initialize `raw` with the decompressed payload.
6. For each `d_rec` in `reversed(chain)`:
   - Decompress `d_rec.payload` using `zlib.decompress(...)`, raising `RevlogIntegrityError` if decompression fails.
   - Update `raw` by applying the delta using `apply_delta(raw, delta_bytes)`.
7. Verify the target record `rec = records[rev_id]`:
   - Ensure `len(raw) == rec.raw_len`.
   - Calculate `p1_oid` as `b"\x00" * 32` if `rec.parent_rev == NULL_REV` otherwise `records[rec.parent_rev].node_oid`.
   - Calculate `p2_oid` as `b"\x00" * 32` if `rec.second_parent_rev == NULL_REV` otherwise `records[rec.second_parent_rev].node_oid`.
   - Ensure `compute_node_oid(raw, p1_oid, p2_oid) == rec.node_oid`.
   - If any verification fails, raise `RevlogIntegrityError`.
8. Return `raw`.

### S14 (section_chars=1825, leaf_chars=1264)

**Factoid Specification Unit**

Given a list of revision records, construct a binary representation of a revlog file:

1. **Header Construction**:
   - Create a header consisting of the magic number `b'GITREVLOG\x00\x00\x00\x00\x00\x00\x00\x00'` followed by the number of records as a 4-byte big-endian integer.

2. **Index Table Creation**:
   - For each record in the list, ensure it meets the following criteria:
     - `rec.rev_id == idx`
     - `len(rec.node_oid) == 32`
     - `len(rec.payload) == rec.payload_len`
     - `rec.kind in (KIND_SNAPSHOT, KIND_DELTA)`
   - Calculate the SHA-256 hash of the payload using `hashlib.sha256(rec.payload).digest()`.
   - Pack the record details into a fixed-size structure using `struct.pack(INDEX_ENTRY_STRUCT, rec.rev_id, rec.parent_rev, rec.second_parent_rev, rec.base_rev, rec.kind, rec.payload_len, rec.node_oid, payload_sha256)`.

3. **Data Frames Construction**:
   - Append each record's raw length (as a 8-byte big-endian unsigned integer) followed by the payload to the body.

4. **Footer Calculation**:
   - Compute the SHA-256 hash of the entire body using `hashlib.sha256(body).digest()`.

5. **Return Value**:
   - The function should return a dictionary containing the constructed body and footer hash.

### S15 (section_chars=1824, leaf_chars=1358)

### `write_revlog(out_path: Union[Path, str], records: List[RevRecord]) -> Dict[str, Any]`
- **Purpose**: Builds a revlog file at `out_path` containing records.
- **Parameters**:
  - `out_path`: The path where the revlog file will be written.
  - `records`: A list of `RevRecord` objects representing the revisions.
- **Returns**: A dictionary containing metadata about the revlog file.
- **Steps**:
  1. Construct the `body` buffer:
     - Add the header (magic number and revision count).
     - For each record, pack its index entry and append the raw data.
  2. Calculate the footer SHA-256 hash of the `body`.
  3. Write the `body` followed by the footer hash to the specified `out_path`.
  4. Count the number of snapshots and deltas.
  5. Return a dictionary with the following keys:
     - `"revisions"`: Total number of revisions.
     - `"snapshots"`: Number of snapshot revisions.
     - `"deltas"`: Number of delta revisions.
     - `"head_oid"`: Node OID of the latest revision.
     - `"revlog_sha256"`: SHA-256 hash of the revlog content.

- **Dependencies**:
  - `MAGIC_HEADER`: The magic header for the revlog format.
  - `KIND_SNAPSHOT` and `KIND_DELTA`: Constants indicating the type of revision.
  - `ENDIANNESS`: Endianness used for packing/unpacking structures.
  - `RevlogIntegrityError`: Exception class for handling integrity errors.

### S16 (section_chars=1761, leaf_chars=372)

Write `body + footer_sha256` to `Path(out_path)` (creating parent directories if needed).  
Count `count_snap` (`kind == KIND_SNAPSHOT`) and `count_delta` (`kind == KIND_DELTA`).  
Return `{"revisions": len(records), "snapshots": count_snap, "deltas": count_delta, "head_oid": records[-1].node_oid.hex() if records else ("00" * 32), "revlog_sha256": footer_sha256.hex()}`.

### S17 (section_chars=1665, leaf_chars=748)

Verify `cursor + rev_count * entry_size <= len(body)`, else raise `RevlogIntegrityError`. Read `rev_count` index entries; for each `idx` verify `rev_id == idx` and `kind in (KIND_SNAPSHOT, KIND_DELTA)`, else raise `RevlogIntegrityError`. Then for each index entry in order, read the data frame: Ensure `cursor + 8 <= len(body)`, unpack `(raw_len,) = struct.unpack_from(">Q", body, cursor)`, `cursor += 8`. Ensure `cursor + payload_len <= len(body)`, slice `payload = body[cursor : cursor + payload_len]`, `cursor += payload_len`. Verify `hashlib.sha256(payload).digest() == payload_sha256`, else raise `RevlogIntegrityError`. Verify `cursor == len(body)` (no trailing or unparsed bytes), else raise `RevlogIntegrityError`. Return `List[RevRecord]`.

### S18 (section_chars=1688, leaf_chars=1440)

**Factoid Specification Unit:**

To validate the integrity of a revision log stored at `revlog_path`, perform the following steps:

1. **Read Records**: Load all records from the revision log using `read_revlog(revlog_path)`.
2. **Verify Each Record**:
   - For each record `rec` in the loaded records:
     - Retrieve the revision content by calling `checkout_revision(records, rec.rev_id)`. This function ensures the delta chain is verified, decompression occurs, and the correct `node_oid` is returned.
     - Traverse the `base_rev` chain to ensure it does not exceed `MAX_DELTA_CHAIN` hops. If it does, raise a `RevlogIntegrityError`.
3. **Calculate Statistics**:
   - Count the number of snapshots (`snaps`) and deltas (`deltas`) in the records.
   - Sum up the raw lengths of all records (`sum_raw_len`).
4. **Return Validation Result**:
   - Return a dictionary containing:
     - `ok`: Set to `True` indicating successful validation.
     - `revisions`: Total number of revisions.
     - `snapshots`: Number of snapshot revisions.
     - `deltas`: Number of delta revisions.
     - `raw_bytes`: Total raw byte length of all revisions.
     - `stored_bytes`: Total byte length of the stored revision log.
     - `compression_ratio`: Ratio of raw bytes to stored bytes, rounded to three decimal places.

This process ensures that the revision log is correctly structured and free of integrity issues before further processing or use.
