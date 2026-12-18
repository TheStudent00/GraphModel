---
id: gst_revlog_rcg.core_data_validation.support.co_node_scaffold
---
# SUPPORT — Co Node Scaffold

Sub-node `core_data_validation` (`gst_revlog_rcg.core_data_validation`)

## Owned `in_file: true` Symbols (implement ONLY these symbols)

- `REVLOG_MAGIC`
- `INDEX_ENTRY_STRUCT`
- `NULL_REV`
- `RevlogIntegrityError`
- `KIND_SNAPSHOT`

## Co-Node Exclusion List (owned by co-nodes — import/assume from shared header, DO NOT redefine)

- `KIND_DELTA`
- `MAX_DELTA_CHAIN`
- `DeltaOp`
- `RevRecord`
- `compute_node_oid`
- `encode_delta`
- `apply_delta`
- `append_revision`
- `checkout_revision`
- `write_revlog`
- `read_revlog`
- `verify_revlog`
- `branch_diff_lines`

## Dependencies & Liaison Brief

- **Dependencies (`DEPS`):** `none`
- **Contract Brief:** Handles fundamental data structures and validation checks.

### `coder_cluster_liaison` Notes

SUB_NODE: core_data_validation | deps: None | symbols: REVLOG_MAGIC, INDEX_ENTRY_STRUCT, NULL_REV, RevlogIntegrityError | brief: Handles fundamental data structures and validation checks.

SUB_NODE: delta_operations | deps: core_data_validation | symbols: DeltaOp, compute_node_oid, encode_delta, apply_delta | brief: Manages delta encoding and decoding operations.

SUB_NODE: revlog_management | deps: delta_operations | symbols: append_revision, write_revlog, read_revlog, verify_revlog | brief: Manages the creation, reading, and verification of revlogs.

SUB_NODE: public_api | deps: revlog_management | symbols: checkout_revision, branch_diff_lines | brief: Provides public API functions for interacting with revlogs.

SUB_NODE: utility_functions | deps: None | symbols: MAX_DELTA_CHAIN | brief: Contains utility functions and constants not directly related to the main operations.

### `lab_cluster_liaison` QA Notes

10-test deterministic CHECK verification plan

### `output_cluster_liaison` Readiness Notes

Settle Answer Canvas across all LLM-chosen sub_nodes

## Matched `SUPPORT_factoid_leaves.md` Excerpts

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
